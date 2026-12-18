//! Weighted sums over the 256 columns of the Bits matrix.

use super::{point, weighted_bits, ZERO};
use binary_jolt_arith::Layout;
use jolt_field::F128;
use rand_chacha::ChaCha20Rng;

/// Weights on the direct columns, the variant columns and the first word.
pub fn bit_weights(rng: &mut ChaCha20Rng) -> Vec<Vec<F128>> {
    let layout = Layout::new(20, 20, 0).unwrap();
    let direct = layout.direct_columns();
    let variant = layout.variant_columns().end;
    let supports: [&dyn Fn(usize) -> bool; 3] = [
        &|column| direct.contains(&column),
        &|column| column < variant,
        &|column| column < 64,
    ];
    supports
        .map(|supported| {
            let mut weights = point(256, rng);
            for (column, weight) in weights.iter_mut().enumerate() {
                if !supported(column) {
                    *weight = ZERO;
                }
            }
            weights
        })
        .into()
}

/// `sum_y weights[y] * Bits[y, j]` for each weight vector and cycle `j`.
pub fn bit_tables(rows: &[[u64; 4]], weights: &[Vec<F128>]) -> Vec<Vec<F128>> {
    weights
        .iter()
        .map(|weights| {
            rows.iter()
                .map(|row| {
                    row.iter()
                        .zip(weights.chunks(64))
                        .map(|(&word, weights)| weighted_bits(weights, word))
                        .sum()
                })
                .collect()
        })
        .collect()
}
