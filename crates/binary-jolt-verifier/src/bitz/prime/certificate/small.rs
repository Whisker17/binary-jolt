//! One-word Montgomery arithmetic for the deterministic certificate leaves.

pub(super) fn gcd(mut a: u128, mut b: u128) -> u128 {
    if a == 0 || b == 0 {
        return a | b;
    }
    let common = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    while b != 0 {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
    }
    a << common
}

fn remainder(mut value: u128, q: u64) -> u64 {
    let modulus = u128::from(q);
    if value >= modulus {
        let shift = modulus.leading_zeros() - value.leading_zeros();
        let mut divisor = modulus << shift;
        for _ in 0..=shift {
            if value >= divisor {
                value -= divisor;
            }
            divisor >>= 1;
        }
    }
    value as u64
}

pub(super) struct Prime64 {
    q: u64,
    negative_inverse: u64,
    one: u64,
    r2: u64,
}

impl Prime64 {
    pub(super) fn new(q: u64) -> Self {
        let mut inverse = 1u64;
        for _ in 0..6 {
            inverse = inverse.wrapping_mul(2u64.wrapping_sub(q.wrapping_mul(inverse)));
        }
        let one = remainder(1u128 << 64, q);
        let r2 = remainder(u128::from(one) * u128::from(one), q);
        Self {
            q,
            negative_inverse: inverse.wrapping_neg(),
            one,
            r2,
        }
    }

    fn mul(&self, a: u64, b: u64) -> u64 {
        let product = u128::from(a) * u128::from(b);
        let low = product as u64;
        let multiplier = low.wrapping_mul(self.negative_inverse);
        let upper = (product >> 64)
            + ((u128::from(multiplier) * u128::from(self.q)) >> 64)
            + u128::from(low != 0);
        let q = u128::from(self.q);
        if upper >= q {
            (upper - q) as u64
        } else {
            upper as u64
        }
    }

    fn pow(&self, base: u128, mut exponent: u128) -> u64 {
        let mut power = self.mul(remainder(base, self.q), self.r2);
        let mut acc = self.one;
        while exponent != 0 {
            if exponent & 1 != 0 {
                acc = self.mul(acc, power);
            }
            exponent >>= 1;
            power = self.mul(power, power);
        }
        acc
    }

    pub(super) fn fermat_fails(&self, base: u128, exponent: u128) -> bool {
        self.pow(base, exponent) != self.one
    }

    pub(super) fn is_prime(n: u64) -> bool {
        if n < 4 || n & 1 == 0 {
            return n == 2 || n == 3;
        }
        let field = Self::new(n);
        let s = (n - 1).trailing_zeros();
        let d = u128::from((n - 1) >> s);
        let minus_one = n - field.one;
        // Sinclair's seven bases are deterministic for all n < 2^64.
        let bases: &[u64] = if n <= u64::from(u32::MAX) {
            &[2, 7, 61]
        } else {
            &[2, 325, 9_375, 28_178, 450_775, 9_780_504, 1_795_265_022]
        };
        bases.iter().all(|&base| {
            let base = remainder(u128::from(base), n);
            if base == 0 {
                return true;
            }
            let mut value = field.pow(u128::from(base), d);
            if value == field.one || value == minus_one {
                return true;
            }
            for _ in 1..s {
                value = field.mul(value, value);
                if value == minus_one {
                    return true;
                }
            }
            false
        })
    }
}
