use super::*;

// keep: (c) a product equal to the near-radix modulus has zero residue and quotient one.
#[test]
fn mulmod_reduces_a_product_equal_to_the_modulus() {
    let flavour = BigintFlavour::from_index(0).unwrap();
    let modulus = flavour.modulus();
    let input = BigintInput::MulMod {
        a: &modulus,
        b: &[1, 0, 0, 0],
    };
    let result = modular_result(flavour, 0x8000_0000, input).unwrap();
    assert_eq!(*result.result(), [0; 4]);
    assert_eq!(*result.quotient(), [1, 0, 0, 0, 0]);
}

// keep: (c) 31-bit batched invmod agrees with BigintOutputs across all inverse moduli and edge cases.
#[test]
fn invmod_u256_matches_reference_across_all_inverse_flavours() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state ^ (state >> 29)
    };
    for idx in 0..BigintFlavour::COUNT as u8 {
        let Some(flavour) = BigintFlavour::from_index(idx).filter(|f| f.is_inverse()) else {
            continue;
        };
        let p = flavour.modulus();
        let mut cases = vec![
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [2, 0, 0, 0],
            [p[0].wrapping_sub(1), p[1], p[2], p[3]],
            [p[0].wrapping_sub(2), p[1], p[2], p[3]],
            p,
            [p[0].wrapping_add(1), p[1], p[2], p[3]],
            [u64::MAX; 4],
            [0, 1, 0, 0],
            [0, 0, 0, 1_u64 << 63],
            [p[0] ^ 1, p[1] ^ (1_u64 << 40), p[2], p[3]],
        ];
        for _ in 0..200 {
            cases.push([next_u64(), next_u64(), next_u64(), next_u64()]);
        }
        for b in cases {
            let expected =
                BigintOutputs::result_from_words(flavour, BigintInput::InvMod { b: &b }).ok();
            let got = invmod_u256(&b, &p);
            assert_eq!(got, expected, "flavour {idx} input {b:?}");
        }
    }
}
