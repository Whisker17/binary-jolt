use binary_jolt_integer::Modulus;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct PrimeWord {
    pub lo: u64,
    pub hi: u64,
}

impl PrimeWord {
    pub(crate) const fn new(value: u128) -> Self {
        Self {
            lo: value as u64,
            hi: (value >> 64) as u64,
        }
    }

    pub(crate) const fn value(self) -> u128 {
        self.lo as u128 | ((self.hi as u128) << 64)
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct PrimeConstants {
    pub q: PrimeWord,
    pub r: PrimeWord,
    pub r2: PrimeWord,
    pub neg_q_inv: u64,
}

impl PrimeConstants {
    pub(crate) fn new(modulus: &Modulus) -> Self {
        modulus.with_proof_prime(|fq| {
            let q = modulus.value();
            let mut inverse = 1u64;
            for _ in 0..6 {
                inverse = inverse.wrapping_mul(2u64.wrapping_sub((q as u64).wrapping_mul(inverse)));
            }
            Self {
                q: PrimeWord::new(q),
                r: PrimeWord::new(fq.to_canonical(fq.radix())),
                r2: PrimeWord::new(fq.to_canonical(fq.square(fq.radix()))),
                neg_q_inv: inverse.wrapping_neg(),
            }
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn valid(&self) -> bool {
        self.q.hi != 0
            && self.q.lo & 1 == 1
            && self.q.lo.wrapping_mul(self.neg_q_inv) == u64::MAX
            && self.r.value() < self.q.value()
            && self.r2.value() < self.q.value()
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[path = "recipe_tests.rs"]
pub(crate) mod recipe_tests;

#[cfg(all(test, feature = "test-utils"))]
#[path = "carry_tests.rs"]
mod carry_tests;
