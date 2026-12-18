use jolt_field::{Accumulator, F128Accumulator, F128};

const ONE: F128 = F128::from_raw(1);

fn gf4_cases<const N: usize>() -> impl Iterator<Item = [F128; N]> {
    // This root of x² + x + 1 embeds GF(4) in the prover's polynomial basis.
    let alpha = F128::from_raw(0x295a_c0b1_f473_1af9_676a_ac9f_a4b2_0b09);
    assert_ne!(alpha, ONE);
    assert_eq!(alpha * alpha, alpha + ONE);
    let elements = [F128::from_raw(0), ONE, alpha, alpha + ONE];
    (0..1_usize << (2 * N))
        .map(move |case| std::array::from_fn(|i| elements[(case >> (2 * i)) & 3]))
}

#[test]
fn router_products_reduce_and_scale_a_sum_once_in_gf4() {
    for [a, b, x, y, c] in gf4_cases() {
        let mut products = F128Accumulator::default();
        products.fmadd(a, x);
        products.fmadd(b, y);
        assert_eq!(c * products.reduce(), (c * a) * x + (c * b) * y);
        assert_eq!(c * (a + b), c * a + c * b);
    }
    for [even, odd, r] in gf4_cases() {
        assert_eq!(even + r * (even + odd), (ONE + r) * even + r * odd);
    }
}

#[test]
fn whir_bridge_contractions_preserve_the_weighted_sum_in_gf4() {
    for [d0, d1, w0, w1, r] in gf4_cases() {
        let odd = w0 + w1;
        let even = d0 + d1 + odd;
        let contracted = (w0 + (ONE + r) * d0) + (w1 + (ONE + r) * d1);
        assert_eq!(contracted, (ONE + r) * even + r * odd);
    }

    for [even, odd, shared, r] in gf4_cases() {
        let contracted = ((ONE + r) * even + r * odd) * shared;
        assert_eq!(contracted, (ONE + r) * (even * shared) + r * (odd * shared));
    }
}
