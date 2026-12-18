//! Powers of the generator g = x of order `2^128 - 1`.

use super::{plan::PARTIAL_ROW_LOG, tensor::CoefficientTensor};
use binary_jolt_integer::ProofPrime;
use jolt_field::{Ring, F128};

pub const GENERATOR: F128 = F128::from_raw(2);
const ONE: F128 = F128::from_raw(1);
const WINDOW_BITS: usize = 12;
const WINDOW_COUNT: usize = 128 / WINDOW_BITS;
const LAST_SHIFT: usize = WINDOW_COUNT * WINDOW_BITS;
const LAST_SIZE: usize = 1 << (128 - LAST_SHIFT);
const WINDOW_SIZE: usize = 1 << WINDOW_BITS;
const PARTIAL_BITS: usize = 1 << PARTIAL_ROW_LOG;
type Window = [F128; WINDOW_SIZE];

/// Multiplies polynomial coefficients at compile time using F128's reduction
/// for multiplication by x.
const fn constant_product(mut a: F128, b: F128) -> F128 {
    let mut bits = b.to_raw();
    let mut product = 0;
    while bits != 0 {
        if bits & 1 != 0 {
            product ^= a.to_raw();
        }
        a = a.mul_x();
        bits >>= 1;
    }
    F128::from_raw(product)
}

#[expect(
    clippy::indexing_slicing,
    reason = "bit is bounded by the array length"
)]
const fn make_partial_bases() -> [F128; PARTIAL_BITS] {
    let mut bases = [ONE; PARTIAL_BITS];
    let mut power = GENERATOR;
    let mut bit = 0;
    while bit < PARTIAL_BITS {
        bases[bit] = power;
        power = constant_product(power, power);
        bit += 1;
    }
    bases
}

const PARTIAL_BASES: [F128; PARTIAL_BITS] = make_partial_bases();

#[expect(
    clippy::indexing_slicing,
    reason = "digit is bounded by the array length"
)]
const fn make_window<const SIZE: usize>(base: F128) -> [F128; SIZE] {
    let mut window = [ONE; SIZE];
    let mut digit = 1;
    let mut power = base;
    while digit < window.len() {
        window[digit] = power;
        power = constant_product(power, base);
        digit += 1;
    }
    window
}

/// `T[w][d] = g^(d 2^(WINDOW_BITS·w))`, stored once in the verifier image.
fn windows() -> &'static [Window; WINDOW_COUNT] {
    static TABLE: [Window; WINDOW_COUNT] = [
        const { make_window(PARTIAL_BASES[0]) },
        const { make_window(PARTIAL_BASES[WINDOW_BITS]) },
        const { make_window(PARTIAL_BASES[WINDOW_BITS * 2]) },
        const { make_window(PARTIAL_BASES[WINDOW_BITS * 3]) },
        const { make_window(PARTIAL_BASES[WINDOW_BITS * 4]) },
        const { make_window(PARTIAL_BASES[WINDOW_BITS * 5]) },
        const { make_window(PARTIAL_BASES[WINDOW_BITS * 6]) },
        const { make_window(PARTIAL_BASES[WINDOW_BITS * 7]) },
        const { make_window(PARTIAL_BASES[WINDOW_BITS * 8]) },
        const { make_window(PARTIAL_BASES[WINDOW_BITS * 9]) },
    ];
    &TABLE
}

/// `g^exponent` uses at most ten window products and no squarings.
#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "the last window holds every value of the top eight bits"
)]
pub fn pow_g(exponent: u128) -> F128 {
    static LAST: [F128; LAST_SIZE] = const { make_window(PARTIAL_BASES[LAST_SHIFT]) };
    let power = low_power(exponent);
    let high = (exponent >> LAST_SHIFT) as usize;
    if high == 0 {
        power
    } else {
        power * LAST[high]
    }
}

/// The low 120 bits cover every admitted prime-field lift. The zero digit
/// contributes one, so no per-window branches are needed.
#[inline(always)]
#[expect(
    clippy::indexing_slicing,
    reason = "the digit mask bounds each index in the ten complete windows"
)]
fn low_power(exponent: u128) -> F128 {
    let windows = windows();
    let digit = |w: usize| ((exponent >> (WINDOW_BITS * w)) as usize) & (WINDOW_SIZE - 1);
    windows[0][digit(0)]
        * windows[1][digit(1)]
        * windows[2][digit(2)]
        * windows[3][digit(3)]
        * windows[4][digit(4)]
        * windows[5][digit(5)]
        * windows[6][digit(6)]
        * windows[7][digit(7)]
        * windows[8][digit(8)]
        * windows[9][digit(9)]
}

/// The right-leaf bases `g^(2^k)`, k < 128: k squarings of g.
pub fn partial_bases() -> &'static [F128; PARTIAL_BITS] {
    &PARTIAL_BASES
}

/// How a level's row bases are evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowSource {
    /// The first level: one exponentiation per row coefficient.
    Direct,
    /// A later level, whose low seven row coordinates are the bit position of
    /// a previous partial; `inverse_q` is `g^(-q)`.
    Doubling { inverse_q: F128 },
}

impl RowSource {
    /// Emits row bases and parities in low-coordinate-first order into the caller's storage.
    pub(super) fn collect_rows<'q, R>(
        self,
        prime: &ProofPrime<'q>,
        tensor: &CoefficientTensor<'q>,
        row_log: usize,
        reserve: impl FnOnce(usize) -> R,
        mut push: impl FnMut(&mut R, F128, bool),
    ) -> R {
        match self {
            Self::Direct => {
                let q = prime.modulus().value();
                let coefficients = tensor.canonical_table(prime, 0..row_log);
                let mut rows = reserve(coefficients.len());
                if q <= (1u128 << LAST_SHIFT) {
                    for lift in coefficients {
                        push(&mut rows, low_power(lift), lift & 1 == 1);
                    }
                } else {
                    for lift in coefficients {
                        push(&mut rows, pow_g(lift), lift & 1 == 1);
                    }
                }
                rows
            }
            Self::Doubling { inverse_q } if row_log >= usize::from(PARTIAL_ROW_LOG) => {
                let q = prime.modulus().value();
                let seeds = tensor.canonical_table(prime, usize::from(PARTIAL_ROW_LOG)..row_log);
                let mut rows = reserve(seeds.len() * PARTIAL_BITS);
                for mut lift in seeds {
                    let mut base = pow_g(lift);
                    for position in 0..PARTIAL_BITS {
                        push(&mut rows, base, lift & 1 == 1);
                        if position + 1 < PARTIAL_BITS {
                            // For a row coefficient a, lift(2a) = 2 lift(a) - q [2 lift(a) >= q].
                            // The subtraction bit gives the new parity. The admitted prime
                            // satisfies q < 2^120, so doubling fits.
                            let doubled = lift << 1;
                            base = base.square();
                            if doubled >= q {
                                lift = doubled - q;
                                base *= inverse_q;
                            } else {
                                lift = doubled;
                            }
                        }
                    }
                }
                rows
            }
            Self::Doubling { .. } => {
                let count = 1 << row_log;
                let mut rows = reserve(count);
                for (row, &base) in partial_bases().iter().take(count).enumerate() {
                    push(&mut rows, base, row == 0);
                }
                rows
            }
        }
    }
}

/// `beta_i = g^lift(a_i)` and `lift(a_i) mod 2` for every row of a level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowBases {
    pub bases: Vec<F128>,
    pub parities: Vec<bool>,
}

impl RowBases {
    pub fn new<'q>(
        prime: &ProofPrime<'q>,
        tensor: &CoefficientTensor<'q>,
        row_log: usize,
        source: RowSource,
    ) -> Self {
        source.collect_rows(
            prime,
            tensor,
            row_log,
            |count| Self {
                bases: Vec::with_capacity(count),
                parities: Vec::with_capacity(count),
            },
            |rows, base, parity| {
                rows.bases.push(base);
                rows.parities.push(parity);
            },
        )
    }

    pub fn len(&self) -> usize {
        self.bases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bases.is_empty()
    }
}

/// `g^(-q) = g^(M - q)`, shared by every later level's recurrence.
pub fn inverse_q_power(q: u128) -> F128 {
    pow_g(u128::MAX - q)
}

#[cfg(test)]
mod tests {
    use super::{partial_bases, pow_g, GENERATOR};
    use jolt_field::{Ring, F128};

    fn square_and_multiply(exponent: u128) -> F128 {
        (0..128).rev().fold(F128::from_raw(1), |acc, bit| {
            let acc = acc.square();
            if exponent >> bit & 1 == 1 {
                acc * GENERATOR
            } else {
                acc
            }
        })
    }

    #[test]
    fn windowed_powers_match_square_and_multiply() {
        for exponent in [
            0,
            1,
            2,
            255,
            256,
            2047,
            2048,
            4095,
            4096,
            0xdead_beef,
            (1 << 120) - 1,
            1 << 120,
            1 << 121,
            1 << 127,
            u128::MAX - 7,
            u128::MAX - 1,
            u128::MAX,
        ] {
            assert_eq!(pow_g(exponent), square_and_multiply(exponent));
        }
        assert_eq!(pow_g(u128::MAX), F128::from_raw(1), "g has order 2^128 - 1");
        assert_eq!(
            partial_bases().last().copied(),
            Some(square_and_multiply(1 << 127))
        );
    }
}
