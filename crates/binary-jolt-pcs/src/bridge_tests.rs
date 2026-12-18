use super::{
    low_split_bits, BridgePhi, BridgeTables, FoldedBridge, PhiTables, DIRECT_PHI_ROWS, PHI_WORDS,
};
use crate::open::test_support::{on_threads, packed, phi, Words};
use binary_jolt_verifier::commitment::{BitsGeometry, BitsOpening, FaceClaim};
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::whir::bridge::{slice_claims, tau};
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use jolt_field::{One, Zero, F128};

fn symbol(row: &[u64; 4], g: usize) -> F128 {
    packed([row[2 * g], row[2 * g + 1]])
}

// General E multiplication and bit-by-bit weights are the independent oracle.
fn reference_first_round(rows: &[[u64; 4]], point: &[F128], alpha: F128) -> [F128; 2] {
    let mut out = [F128::zero(); 2];
    for (k, row) in rows.iter().enumerate() {
        let w0 = phi(eq_index(point, 2 * k).unwrap(), alpha);
        let w1 = phi(eq_index(point, 2 * k + 1).unwrap(), alpha);
        let p0 = symbol(row, 0);
        let p1 = symbol(row, 1);
        out[0] += p0 * w0;
        out[1] += (p0 + p1) * (w0 + w1);
    }
    out
}

// keep: (c) bridge weight tables against the coordinate definition
#[test]
fn composed_phi_tables_match_bit_definition() {
    let alpha = F128::from_raw(2);
    let e = F128::from_raw(1u128 << 127);
    let tables = PhiTables::new(alpha, F128::from_raw(3)).unwrap();
    assert_eq!(phi(e, alpha), e);
    assert_eq!(tables.evaluate(e)[0], e);
    assert_ne!(tables.evaluate(e)[0], e * alpha);
    let mut rng = Words(0x8132_9014_1785_efa1);
    for r0 in [F128::zero(), F128::one(), F128::from_raw(2), rng.element()] {
        let alpha = rng.element();
        let tables = PhiTables::new(alpha, r0).unwrap();
        for bit in 0..128 {
            let e = F128::from_raw(1 << bit);
            assert_eq!(tables.evaluate(e), [phi(e, alpha), phi(r0 * e, alpha)]);
        }
        for _ in 0..256 {
            let e = rng.element();
            assert_eq!(tables.evaluate(e), [phi(e, alpha), phi(r0 * e, alpha)]);
        }
    }
}

// keep: (c) small bridge weights against every basis coordinate
#[test]
fn small_bridge_phi_uses_bounded_storage_and_linear_basis() {
    let mut rng = Words(0x49d2_6081_74be_a2f3);
    let alpha = rng.element();
    for dimension in [2usize, 6, 7] {
        let point = rng.elements(dimension);
        let tables = BridgeTables::new(&point, alpha).unwrap();
        match &tables.phi {
            BridgePhi::Direct { powers, .. } => {
                assert!(tables.pairs <= DIRECT_PHI_ROWS);
                assert_eq!(powers.len(), 128);
                assert_eq!(powers.capacity() * std::mem::size_of::<F128>(), 2048);
            }
            BridgePhi::Byte(phi) => {
                assert!(tables.pairs > DIRECT_PHI_ROWS);
                assert_eq!(
                    phi.entries.capacity() * std::mem::size_of::<[u64; PHI_WORDS]>(),
                    131_072,
                );
            }
        }
        for bit in 0..128 {
            let e = F128::from_raw(1 << bit);
            let actual = match &tables.phi {
                BridgePhi::Byte(phi) => phi.evaluate(e),
                BridgePhi::Direct { powers, r0 } => [
                    PhiTables::from_bits(powers, e),
                    PhiTables::from_bits(powers, *r0 * e),
                ],
            };
            assert_eq!(actual, [phi(e, alpha), phi(point[0] * e, alpha)]);
        }
    }
}

// keep: (c) fused bridge rounds against dense field evaluation
#[test]
fn fused_round_and_fold_match_dense_definition_all_small_sizes() {
    let mut rng = Words(0x7869_2017_11e2_8123);
    for t in 1..=11 {
        let rows = rng.rows(t);
        for kind in 0..3 {
            let repeated = rng.element();
            let point: Vec<_> = (0..=t)
                .map(|bit| match kind {
                    0 => rng.element(),
                    1 => F128::from_raw((bit & 1) as u128),
                    _ => repeated,
                })
                .collect();
            let alpha = rng.element();
            let expected = reference_first_round(&rows, &point, alpha);
            let composed = BridgeTables::new(&point, alpha)
                .unwrap()
                .first_round_composed(&rows)
                .unwrap();
            assert_eq!(composed.coefficients(), expected);
            let first = BridgeTables::new(&point, alpha)
                .unwrap()
                .first_round(&rows)
                .unwrap();
            assert_eq!(first.coefficients(), expected, "t={t}, coordinates={kind}");
            let (w0, d) = first.weights();
            for k in 0..rows.len() {
                let a = phi(eq_index(&point, 2 * k).unwrap(), alpha);
                let b = phi(eq_index(&point, 2 * k + 1).unwrap(), alpha);
                assert_eq!(w0[k], a);
                assert_eq!(d[k], a + b);
            }
            let challenge = rng.element();
            for folded in [
                first.fold(&rows, challenge).unwrap(),
                composed.fold_composed(&rows, challenge).unwrap(),
            ] {
                for (k, row) in rows.iter().enumerate() {
                    let a = phi(eq_index(&point, 2 * k).unwrap(), alpha);
                    let b = phi(eq_index(&point, 2 * k + 1).unwrap(), alpha);
                    assert_eq!(
                        folded.message[k],
                        symbol(row, 0) + challenge * (symbol(row, 0) + symbol(row, 1))
                    );
                    assert_eq!(folded.weight[k], a + challenge * (a + b));
                }
            }
        }
    }
}

// keep: (c) bridge claim against bitwise multilinear evaluation
#[test]
fn bridge_claim_matches_bitwise_f128_table_evaluation() {
    let mut rng = Words(0x611b_d571_eca2_9348);
    for t in 1..=10 {
        let rows = rng.rows(t);
        let cycle = rng.elements(t);
        let rho = std::array::from_fn::<_, 8, _>(|_| rng.element());
        let mut columns = [F128::zero(); 256];
        let mut value = F128::zero();
        let column_weights: Vec<_> = (0..256).map(|col| eq_index(&rho, col).unwrap()).collect();
        for (j, row) in rows.iter().enumerate() {
            let cycle_weight = eq_index(&cycle, j).unwrap();
            for col in 0..256 {
                if row[col / 64] >> (col % 64) & 1 != 0 {
                    columns[col] += cycle_weight;
                    value += cycle_weight * column_weights[col];
                }
            }
        }
        let request = BitsOpening {
            geometry: BitsGeometry { log_rows: t },
            column_point: &rho,
            row_point: &cycle,
            columns: &columns,
        };
        let slices = slice_claims(
            &FaceClaim {
                row_point: request.row_point,
                column_point: request.column_point,
                columns: request.columns,
            },
            request.geometry,
        )
        .unwrap();
        let reconstructed: F128 = slices
            .iter()
            .enumerate()
            .map(|(b, s)| *s * eq_index(&rho[..7], b).unwrap())
            .sum();
        assert_eq!(reconstructed, value);
        assert_eq!(request.value(), value);
        let point: Vec<_> = std::iter::once(rho[7])
            .chain(cycle.iter().copied())
            .collect();
        let alpha = rng.element();
        let first = BridgeTables::new(&point, alpha)
            .unwrap()
            .first_round(&rows)
            .unwrap();
        let (w0, d) = first.weights();
        let inner: F128 = rows
            .iter()
            .enumerate()
            .map(|(k, row)| symbol(row, 0) * w0[k] + symbol(row, 1) * (w0[k] + d[k]))
            .sum();
        assert_eq!(tau(&slices, alpha), inner);
        if t == 1 {
            let dense =
                FoldedBridge::dense(&[rows[0], rows[1]], &[point[0], point[1]], alpha).unwrap();
            for z in 0..4 {
                assert_eq!(dense.message[z], symbol(&rows[z / 2], z % 2));
                assert_eq!(dense.weight[z], phi(eq_index(&point, z).unwrap(), alpha));
            }
            assert_eq!(
                dense
                    .message
                    .iter()
                    .zip(&dense.weight)
                    .map(|(p, w)| *p * *w)
                    .sum::<F128>(),
                inner
            );
        }
    }
}

// keep: (c) bridge coefficients, messages and weights are independent of thread count
#[test]
fn streaming_round_is_deterministic_on_one_and_twelve_threads() {
    let mut rng = Words(0x8793_6123_eca1_8791);
    let rows = rng.rows(11);
    let point = rng.elements(12);
    let alpha = rng.element();
    let challenge = rng.element();
    let run = |threads| {
        on_threads(threads, || {
            let first = BridgeTables::new(&point, alpha)
                .unwrap()
                .first_round(&rows)
                .unwrap();
            let coefficients = first.coefficients();
            let folded = first.fold(&rows, challenge).unwrap();
            (coefficients, folded.message, folded.weight)
        })
    };
    assert_eq!(run(1), run(12));
}

// keep: (e) bridge rejects invalid dimensions and row shapes
#[test]
fn bridge_dimension_and_row_faults_are_typed() {
    let alpha = F128::one();
    for mu in [0usize, 1, 34] {
        assert!(matches!(
            BridgeTables::new(&vec![F128::one(); mu], alpha),
            Err(WhirError::UnsupportedGeometry { .. })
        ));
    }
    let result = BridgeTables::new(&[F128::zero(); 2], alpha)
        .unwrap()
        .first_round(&[]);
    assert!(matches!(
        result,
        Err(WhirError::Shape {
            part: WhirPart::Rows,
            expected: 2,
            actual: 0
        })
    ));
    let first = BridgeTables::new(&[F128::zero(); 2], alpha)
        .unwrap()
        .first_round(&[[0; 4]; 2])
        .unwrap();
    assert!(matches!(
        first.fold(&[], alpha),
        Err(WhirError::Shape {
            part: WhirPart::Rows,
            expected: 2,
            actual: 0
        })
    ));
    // Large dimensions exercise only split storage, never a 2^t equality allocation.
    for t in 1..=32 {
        let point = vec![F128::one(); t + 1];
        let tables = BridgeTables::new(&point, alpha).unwrap();
        let lo_bits = low_split_bits(t);
        assert_eq!(tables.low.len(), 1 << lo_bits);
        assert_eq!(tables.high.len(), 1 << (t - lo_bits));
        assert!(tables.high.len() <= 1 << 16);
        assert_eq!(
            tables.low[0],
            if t < 2 { F128::one() } else { F128::zero() }
        );
        assert_eq!(*tables.low.last().unwrap(), F128::one());
        assert_eq!(*tables.high.last().unwrap(), F128::one());
        let fold = BridgeTables::fold_tables(&point, alpha, F128::one()).unwrap();
        assert_eq!(fold.low.len(), 1 << (t / 2));
        assert_eq!(fold.high.len(), 1 << (t - t / 2));
    }
}
