//! Shared native and std RV64 field API contract workload.

use jolt_algebra::signed::S256;
use jolt_algebra::{Accumulator, F128Accumulator, Ring, F128};
use std::hint::black_box;

pub const RESULT_COUNT: usize = 14;
pub const OUTPUT_BYTES: usize = 512;
pub const INPUT_BYTES: usize = 40;

#[derive(Clone, Copy, Debug)]
#[repr(u64)]
pub enum Operation {
    Control = 2,
    Multiply = 3,
    Square = 4,
    WordMultiply = 5,
    Accumulate = 6,
}

impl Operation {
    pub fn from_mode(mode: u64) -> Option<Self> {
        match mode {
            2 => Some(Self::Control),
            3 => Some(Self::Multiply),
            4 => Some(Self::Square),
            5 => Some(Self::WordMultiply),
            6 => Some(Self::Accumulate),
            _ => None,
        }
    }
}

#[inline(never)]
pub fn evaluate_operation(operation: Operation, left: u128, right: u128) -> u128 {
    let a = F128::from_raw(black_box(left));
    let b = F128::from_raw(black_box(right));
    match operation {
        Operation::Control => a,
        Operation::Multiply => a * b,
        Operation::Square => a.square(),
        Operation::WordMultiply => a.mul_word(b.to_raw() as u64),
        Operation::Accumulate => {
            let mut sum = F128Accumulator::default();
            sum.add(a);
            sum.fmadd(a, b);
            sum.reduce()
        }
    }
    .to_raw()
}

#[derive(Clone, Copy, Debug)]
pub enum Workload {
    Library,
    DirectAbi,
    Operation(Operation),
    Gkr,
    Lease,
    #[cfg(feature = "prover")]
    GkrAccumulator,
    Services,
}

impl Workload {
    pub fn from_mode(mode: u64) -> Option<Self> {
        if let Some(operation) = Operation::from_mode(mode) {
            return Some(Self::Operation(operation));
        }
        [
            Self::Library,
            Self::DirectAbi,
            Self::Gkr,
            Self::Lease,
            #[cfg(feature = "prover")]
            Self::GkrAccumulator,
            Self::Services,
        ]
        .into_iter()
        .find(|workload| workload.mode() == mode)
    }

    pub fn mode(self) -> u64 {
        match self {
            Self::Library => 0,
            Self::DirectAbi => 1,
            Self::Operation(operation) => operation as u64,
            Self::Gkr => 7,
            Self::Lease => 8,
            #[cfg(feature = "prover")]
            Self::GkrAccumulator => 9,
            Self::Services => 10,
        }
    }
}

#[inline(never)]
pub fn evaluate(left: u128, right: u128) -> [u128; RESULT_COUNT] {
    let a = F128::from_raw(black_box(left));
    let b = F128::from_raw(black_box(right));
    let word = black_box(right as u64);
    let mut sum = F128Accumulator::default();
    sum.fmadd(a, b);
    sum.add(a);
    let mut other = F128Accumulator::default();
    other.fmadd_word(b, word);
    sum.merge(other);
    let mut even = F128Accumulator::default();
    even.fmadd_u64(a, black_box(2));
    even.fmadd_i128(b, black_box(-4));
    let mut odd = F128Accumulator::default();
    odd.fmadd_u128(a, black_box(u128::MAX));
    odd.fmadd_i64(b, black_box(-3));
    let mut bools = F128Accumulator::default();
    bools.fmadd_bool(a, black_box(true));
    bools.fmadd_bool(b, black_box(false));
    let mut scalar_mix = F128Accumulator::default();
    scalar_mix.fmadd_u8(a, black_box(255));
    scalar_mix.fmadd_signed_u64(b, black_box(u64::MAX), black_box(false));
    scalar_mix.fmadd_s256(a, &S256::new(black_box([2, u64::MAX, 1, 1]), false));
    let reduced = sum.reduce();
    sum.add(b);
    let mut chain = a;
    for index in 0..8 {
        chain = black_box(chain * b + F128::from_raw(black_box(index)));
    }
    [
        (a * b).to_raw(),
        a.square().to_raw(),
        a.mul_word(word).to_raw(),
        reduced.to_raw(),
        even.reduce().to_raw(),
        odd.reduce().to_raw(),
        bools.reduce().to_raw(),
        a.mul_u64(black_box(2)).to_raw(),
        a.mul_u128(black_box(u128::MAX)).to_raw(),
        (a * (a + b) + a.square() + a * b).to_raw(),
        chain.to_raw(),
        F128Accumulator::default().reduce().to_raw(),
        scalar_mix.reduce().to_raw(),
        sum.reduce().to_raw(),
    ]
}

/// The same public GKR field operations used by the Keccak verifier.
#[inline(never)]
pub fn evaluate_gkr(left: u128, right: u128) -> [u128; 5] {
    use binary_jolt_keccak_gkr::F128;
    let a = F128::from_raw(black_box(left));
    let b = F128::from_raw(black_box(right));
    let mut chain = a;
    for index in 0..8 {
        chain = black_box(chain * b + F128::from_raw(black_box(index)));
    }
    [
        (a * b).to_raw(),
        a.square().to_raw(),
        (a * b + b * a).to_raw(),
        (a * (a + b) + a.square() + a * b).to_raw(),
        chain.to_raw(),
    ]
}

/// Accumulate and merge products with the field accumulator used by the GKR prover.
#[cfg(feature = "prover")]
pub fn evaluate_gkr_accumulator(left: u128, right: u128) -> [u128; 3] {
    let a = F128::from_raw(black_box(left));
    let b = F128::from_raw(black_box(right));
    let mut sum = F128Accumulator::default();
    sum.fmadd(a, b);
    let product = sum.reduce();
    let mut other = F128Accumulator::default();
    other.fmadd(a, a);
    sum.merge(other);
    let merged = sum.reduce();
    sum.fmadd(b, a);
    [product.to_raw(), merged.to_raw(), sum.reduce().to_raw()]
}

/// Enter the verifier's serial modulus lease without allocating or starting a pool.
pub fn evaluate_lease() -> Option<u128> {
    use binary_jolt_integer::Modulus;
    let modulus = Modulus::new((1u128 << 116) + 33).ok()?;
    modulus
        .with_lease(|fq| fq.to_canonical(fq.mul(fq.from_u64(6), fq.from_u64(7))))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::{evaluate_operation, Operation, Workload};

    #[test]
    fn accumulator_mode_requires_prover() {
        assert_eq!(Workload::from_mode(9).is_some(), cfg!(feature = "prover"));
        assert!(matches!(
            Workload::from_mode(3),
            Some(Workload::Operation(Operation::Multiply))
        ));
        assert_eq!(evaluate_operation(Operation::Multiply, 1, 2), 2);
    }
}
