use super::{words, Layer, LayerInputs, PACKS, PROD_BITS};
use crate::keccak::{along, BITS};
use crate::kernels::{embed_portable, products_portable};
use crate::tests::setup;
use crate::witness::{Extent, BLOCK};
use crate::F128;
use jolt_field::Zero;

// keep: (c) Compare every packed coefficient with direct sums over one and three blocks.
#[test]
fn products_match_scalar_at_weight_boundaries() {
    for (depth, zero) in [(24, true), (24, false), (8, false)] {
        let (witness, _) = setup(BLOCK, depth);
        let mut extent = Extent::from_committed(&witness).unwrap();
        extent.advance(0, &witness.committed);
        let weights = [0, 1, 1 << 127, u128::MAX].map(F128::from_raw);
        let inputs = LayerInputs {
            point: Vec::new(),
            weights: (0..BITS)
                .map(|j| weights[if zero { 0 } else { j % 4 }])
                .collect(),
            blocks: vec![weights[3], weights[0], weights[2]],
        };
        let mut expected = vec![[F128::zero(); PROD_BITS]; PACKS];
        for segment in 0..extent.shape.segments() {
            let block = extent.block(segment, 0);
            let embedded: Vec<_> = (0..BITS).map(|j| embed_portable(words(block, j))).collect();
            for (j, &weight) in inputs.weights.iter().enumerate() {
                let products =
                    products_portable(&embedded[j], &embedded[along(j, 1)], &embedded[along(j, 2)]);
                for (row, mut bits) in expected.iter_mut().zip(products) {
                    while bits != 0 {
                        row[bits.trailing_zeros() as usize] += weight * inputs.blocks[segment];
                        bits &= bits - 1;
                    }
                }
            }
        }
        assert_eq!(Layer { extent: &extent }.pack_products(&inputs), expected);
    }
}
