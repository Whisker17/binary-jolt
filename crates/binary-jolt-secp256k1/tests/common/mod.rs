use binary_jolt_secp256k1::{Backend, Modulus, Software, N, P, U256, ZERO};

/// [`Software`] that fails the test when a `div` divisor is a multiple of
/// its modulus, the input on which the tracer aborts `INVMOD`, and counts
/// divisions modulo `P` and `N`.
#[derive(Default)]
pub struct Guarded {
    pub divisions: [usize; 2],
}

impl Backend for Guarded {
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        Software.mul(modulus, a, b)
    }

    fn div(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        let m = if modulus == Modulus::Base { P } else { N };
        assert!(![ZERO, m].contains(b), "zero divisor modulo {modulus:?}");
        self.divisions[usize::from(modulus == Modulus::Order)] += 1;
        Software.div(modulus, a, b)
    }
}
