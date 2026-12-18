#![expect(
    unsafe_code,
    clippy::unwrap_used,
    reason = "fixed-size test arrays satisfy the host conformance FFI"
)]

use super::{PrimeConstants, PrimeWord};
use binary_jolt_integer::Modulus;
use jolt_field::F128;

extern "C" {
    fn binary_jolt_recipe_affine(
        constants: *const PrimeConstants,
        low: *const PrimeWord,
        high: *const PrimeWord,
        challenge: *const PrimeWord,
        out: *mut PrimeWord,
    );
    fn binary_jolt_recipe_product(
        arity: u32,
        at_one: bool,
        values: *const PrimeWord,
        slopes: *const PrimeWord,
        out: *mut PrimeWord,
    );
    fn binary_jolt_recipe_nodes(coefficients: *const PrimeWord, out: *mut PrimeWord);
    fn binary_jolt_recipe_binary_product(
        weights: *const PrimeWord,
        values: *const PrimeWord,
        out: *mut PrimeWord,
    );
    fn binary_jolt_recipe_attachment(
        claim: *const PrimeWord,
        sums: *const PrimeWord,
        out: *mut PrimeWord,
    );
    fn binary_jolt_recipe_rank_one(
        constants: *const PrimeConstants,
        at_one: bool,
        a: *const PrimeWord,
        b: *const PrimeWord,
        c: *const PrimeWord,
        out: *mut PrimeWord,
    );
    fn binary_jolt_recipe_query_product(
        constants: *const PrimeConstants,
        weights: *const PrimeWord,
        values: *const PrimeWord,
        out: *mut PrimeWord,
    );
    fn binary_jolt_recipe_query(
        constants: *const PrimeConstants,
        claim: *const PrimeWord,
        sums: *const PrimeWord,
        out: *mut PrimeWord,
    );
    pub(crate) fn binary_jolt_recipe_zerocheck(
        constants: *const PrimeConstants,
        at_one: bool,
        tau: *const PrimeWord,
        claim: *const PrimeWord,
        value: *const PrimeWord,
        inverse: *const PrimeWord,
        leading: *const PrimeWord,
        out: *mut PrimeWord,
    );
}

#[test]
fn generated_binary_recipes_match_defining_products_and_raw_nodes() {
    for bits in [0, 1, 1 << 127, u128::MAX] {
        let values = [bits, bits ^ 0x13, bits ^ 0x25, bits ^ 0x3b].map(PrimeWord::new);
        let slopes = [bits ^ 0x47, bits ^ 0x59, bits ^ 0x61, bits ^ 0x73].map(PrimeWord::new);
        for arity in [2, 4] {
            for at_one in [false, true] {
                let mut out = [PrimeWord::default(); 4];
                // SAFETY: both input arrays hold at least arity elements; output holds four nodes.
                unsafe {
                    binary_jolt_recipe_product(
                        arity,
                        at_one,
                        values.as_ptr(),
                        slopes.as_ptr(),
                        out.as_mut_ptr(),
                    );
                };
                for (actual, node) in out.into_iter().zip([u128::from(at_one), 2, 3, 4]) {
                    let x = F128::from_raw(node);
                    let expected = values
                        .iter()
                        .zip(&slopes)
                        .take(arity as usize)
                        .map(|(value, slope)| {
                            F128::from_raw(value.value()) + x * F128::from_raw(slope.value())
                        })
                        .product::<F128>();
                    assert_eq!(actual.value(), expected.to_raw());
                }
            }
        }
        let coefficients = [bits, bits ^ 0x89, bits ^ 0x97].map(PrimeWord::new);
        let mut nodes = [PrimeWord::default(); 7];
        // SAFETY: the bridge reads three coefficients and writes seven nodes.
        unsafe { binary_jolt_recipe_nodes(coefficients.as_ptr(), nodes.as_mut_ptr()) };
        for (actual, raw_node) in nodes.into_iter().zip(2..=8) {
            let x = F128::from_raw(raw_node);
            let expected = coefficients
                .iter()
                .rev()
                .fold(F128::from_raw(0), |value, c| {
                    value * x + F128::from_raw(c.value())
                });
            assert_eq!(actual.value(), expected.to_raw());
        }
    }
}

#[test]
fn generated_binary_attachment_matches_product_defining_sum() {
    let pairs = [([2, 7], [11, 19]), ([23, 0], [0, 31]), ([0, 37], [41, 0])];
    let mut sums = [F128::from_raw(0); 2];
    for (weights, values) in pairs {
        let weights = weights.map(PrimeWord::new);
        let values = values.map(PrimeWord::new);
        let mut out = [PrimeWord::default(); 2];
        // SAFETY: the bridge reads two weights and two values, then writes two products.
        unsafe {
            binary_jolt_recipe_binary_product(weights.as_ptr(), values.as_ptr(), out.as_mut_ptr());
        };
        for (sum, word) in sums.iter_mut().zip(out) {
            *sum += F128::from_raw(word.value());
        }
    }
    let evaluate = |r: F128| {
        pairs
            .iter()
            .map(|(w, v)| {
                let bind = |v: &[u128; 2]| {
                    (F128::from_raw(1) + r) * F128::from_raw(v[0]) + r * F128::from_raw(v[1])
                };
                bind(w) * bind(v)
            })
            .sum::<F128>()
    };
    let claim =
        PrimeWord::new((evaluate(F128::from_raw(0)) + evaluate(F128::from_raw(1))).to_raw());
    let sums = sums.map(|v| PrimeWord::new(v.to_raw()));
    let mut coefficients = [PrimeWord::default(); 3];
    // SAFETY: the bridge reads one claim and two sums, then writes three coefficients.
    unsafe {
        binary_jolt_recipe_attachment(&raw const claim, sums.as_ptr(), coefficients.as_mut_ptr());
    };
    for r in [0, 1, 2, 17, u128::MAX].map(F128::from_raw) {
        let actual = coefficients
            .iter()
            .rev()
            .fold(F128::from_raw(0), |v, c| v * r + F128::from_raw(c.value()));
        assert_eq!(actual, evaluate(r));
    }
}

#[test]
fn generated_prime_recipes_match_defining_sums_at_modulus_edges() {
    for q in [
        (1 << 64) + 13,
        (18_014_398_509_481_932 << 64) | 1,
        (1 << 118) - 5,
        (1 << 127) - 1,
        u128::MAX - 158,
    ] {
        let modulus = Modulus::new(q).unwrap();
        let constants = PrimeConstants::new(&modulus);
        modulus.with_proof_prime(|fq| {
            let zero = fq.zero();
            let one = fq.one();
            let pairs = [
                ([q - 1, 7], [11, q - 2], [13, 17]),
                ([0, 19], [0, 23], [0, 29]),
                ([31, 0], [37, 0], [41, 0]),
                ([43, 43], [47, 47], [2021, 2021]),
            ];
            let weights = [q - 1, 3, 5, 7].map(|v| fq.reduce_u128(v));
            let defining_sum = |r| {
                pairs.iter().zip(weights).fold(zero, |sum, ((a, b, c), w)| {
                    let bind = |v: &[u128; 2]| {
                        fq.add(
                            fq.mul(fq.sub(one, r), fq.reduce_u128(v[0])),
                            fq.mul(r, fq.reduce_u128(v[1])),
                        )
                    };
                    fq.add(sum, fq.mul(w, fq.sub(fq.mul(bind(a), bind(b)), bind(c))))
                })
            };
            for tau in [zero, one, fq.reduce_u128(q - 1)] {
                let at_one = tau == zero;
                let mut sums = [zero; 2];
                for ((a, b, c), weight) in pairs.into_iter().zip(weights) {
                    let (a, b, c) = (
                        a.map(PrimeWord::new),
                        b.map(PrimeWord::new),
                        c.map(PrimeWord::new),
                    );
                    let mut out = [PrimeWord::default(); 2];
                    // SAFETY: each input pair and the output have two words; constants match q.
                    unsafe {
                        binary_jolt_recipe_rank_one(
                            &raw const constants,
                            at_one,
                            a.as_ptr(),
                            b.as_ptr(),
                            c.as_ptr(),
                            out.as_mut_ptr(),
                        );
                    };
                    for (sum, word) in sums.iter_mut().zip(out) {
                        *sum = fq.add(
                            *sum,
                            fq.mul(weight, fq.from_canonical(word.value()).unwrap()),
                        );
                    }
                }
                let claim = fq.add(
                    fq.mul(fq.sub(one, tau), defining_sum(zero)),
                    fq.mul(tau, defining_sum(one)),
                );
                let value = PrimeWord::new(fq.to_canonical(sums[0]));
                let leading = PrimeWord::new(fq.to_canonical(sums[1]));
                let inverse = PrimeWord::new(if at_one {
                    0
                } else {
                    fq.to_canonical(fq.inverse(tau).unwrap())
                });
                let tau_word = PrimeWord::new(fq.to_canonical(tau));
                let claim_word = PrimeWord::new(fq.to_canonical(claim));
                let mut out = [PrimeWord::default(); 3];
                // SAFETY: all scalar pointers reference one word, and output has three coefficients.
                unsafe {
                    binary_jolt_recipe_zerocheck(
                        &raw const constants,
                        at_one,
                        &raw const tau_word,
                        &raw const claim_word,
                        &raw const value,
                        &raw const inverse,
                        &raw const leading,
                        out.as_mut_ptr(),
                    );
                };
                let coefficients = out.map(|v| fq.from_canonical(v.value()).unwrap());
                for r in [zero, one, fq.from_u64(17), fq.reduce_u128(q - 1)] {
                    let actual = coefficients
                        .iter()
                        .rev()
                        .fold(zero, |v, &c| fq.add(fq.mul(v, r), c));
                    assert_eq!(actual, defining_sum(r), "q={q}, tau={tau:?}");
                }
            }
            let query_pairs = [
                ([q - 1, 7], [11, q - 2]),
                ([23, 0], [0, 31]),
                ([0, 37], [41, 0]),
                ([43, 47], [53, 53]),
            ];
            let evaluate = |r| {
                query_pairs.iter().fold(zero, |sum, (w, x)| {
                    let bind = |v: &[u128; 2]| {
                        fq.add(
                            fq.mul(fq.sub(one, r), fq.reduce_u128(v[0])),
                            fq.mul(r, fq.reduce_u128(v[1])),
                        )
                    };
                    fq.add(sum, fq.mul(bind(w), bind(x)))
                })
            };
            let mut sums = [zero; 2];
            for (weights, values) in query_pairs {
                let (weights, values) = (weights.map(PrimeWord::new), values.map(PrimeWord::new));
                let mut out = [PrimeWord::default(); 2];
                // SAFETY: both inputs and the output contain two words; constants match q.
                unsafe {
                    binary_jolt_recipe_query_product(
                        &raw const constants,
                        weights.as_ptr(),
                        values.as_ptr(),
                        out.as_mut_ptr(),
                    );
                };
                for (sum, v) in sums.iter_mut().zip(out) {
                    *sum = fq.add(*sum, fq.from_canonical(v.value()).unwrap());
                }
            }
            let claim = PrimeWord::new(fq.to_canonical(fq.add(evaluate(zero), evaluate(one))));
            let sums = sums.map(|v| PrimeWord::new(fq.to_canonical(v)));
            let mut out = [PrimeWord::default(); 3];
            // SAFETY: the bridge reads one claim and two sums, then writes three coefficients.
            unsafe {
                binary_jolt_recipe_query(
                    &raw const constants,
                    &raw const claim,
                    sums.as_ptr(),
                    out.as_mut_ptr(),
                );
            };
            let coefficients = out.map(|v| fq.from_canonical(v.value()).unwrap());
            for r in [zero, one, fq.from_u64(17), fq.reduce_u128(q - 1)] {
                let actual = coefficients
                    .iter()
                    .rev()
                    .fold(zero, |v, &c| fq.add(fq.mul(v, r), c));
                assert_eq!(actual, evaluate(r), "q={q}");
            }
        });
    }
}

#[test]
fn generated_affine_bind_matches_multilinear_weights_at_modulus_edges() {
    for q in [
        (1 << 64) + 13,
        (18_014_398_509_481_932 << 64) | 1,
        (1 << 118) - 5,
        (1 << 127) - 1,
        u128::MAX - 158,
    ] {
        let modulus = Modulus::new(q).unwrap();
        let constants = PrimeConstants::new(&modulus);
        modulus.with_proof_prime(|fq| {
            for (low, high) in [(0, q - 1), (q - 1, 0), (q - 1, q - 2), (19, 19)] {
                for challenge in [0, 1, 17, q - 1] {
                    let r = fq.reduce_u128(challenge);
                    let expected = fq.add(
                        fq.mul(fq.sub(fq.one(), r), fq.reduce_u128(low)),
                        fq.mul(r, fq.reduce_u128(high)),
                    );
                    let low = PrimeWord::new(low);
                    let high = PrimeWord::new(high);
                    let challenge = PrimeWord::new(challenge);
                    let mut actual = PrimeWord::default();
                    // SAFETY: every scalar points to one word and constants match the modulus.
                    unsafe {
                        binary_jolt_recipe_affine(
                            &raw const constants,
                            &raw const low,
                            &raw const high,
                            &raw const challenge,
                            &raw mut actual,
                        );
                    }
                    assert_eq!(actual.value(), fq.to_canonical(expected));
                }
            }
        });
    }
}
