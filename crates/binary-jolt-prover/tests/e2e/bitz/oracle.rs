//! Spec-level arithmetic that the exponent and auxiliary tests compare against.
use binary_jolt_integer::ProofPrime;
use binary_jolt_verifier::bitz::{
    plan::{BitzVersion, Levels},
    tensor::CoefficientTensor,
};
use jolt_field::F128;

/// The Mersenne prime `2^89 - 1`, below `2^(128 - 12)`.
pub(super) const Q: u128 = (1 << 89) - 1;

/// The planner's admission of a chain of `(n, r)` levels under the default version.
pub(super) fn levels(shape: &[(u8, u8)]) -> Levels {
    let n = shape.first().map_or(0, |&(n, _)| n);
    let rows = shape.iter().map(|&(_, r)| r).collect::<Vec<_>>();
    let levels = Levels::checked(n, &rows, &BitzVersion::DEFAULT).unwrap();
    let admitted = levels.as_slice().iter();
    assert!(admitted
        .map(|level| (level.n(), level.r()))
        .eq(shape.iter().copied()));
    levels
}

/// splitmix64.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn residue(&mut self) -> u128 {
        ((u128::from(self.next()) << 64) | u128::from(self.next())) % Q
    }
}

/// The first level's tensor factors (canonical residues, low coordinate first) and its input
/// bits, with column 0 all zero.
pub(super) fn instance(shape: &[(u8, u8)], seed: u64) -> (Vec<[u128; 2]>, Vec<bool>) {
    let mut rng = Rng(seed);
    let (n, r) = shape.first().copied().unwrap_or((0, 0));
    let factors = (0..n).map(|_| [rng.residue(), rng.residue()]).collect();
    let bits = (0..1usize << n)
        .map(|s| s >= 1 << r && rng.next() & 1 == 1)
        .collect();
    (factors, bits)
}

pub(super) fn tensor<'q>(prime: ProofPrime<'q>, factors: &[[u128; 2]]) -> CoefficientTensor<'q> {
    CoefficientTensor::new(
        factors
            .iter()
            .map(|pair| pair.map(|value| prime.from_canonical(value).unwrap()))
            .collect(),
    )
}

pub(super) fn words(bits: &[bool]) -> Vec<u64> {
    bits.chunks(64)
        .map(|chunk| {
            let bits = chunk.iter().enumerate();
            bits.map(|(bit, &set)| u64::from(set) << bit).sum()
        })
        .collect()
}

pub(super) fn eq_at(point: &[F128], index: usize) -> F128 {
    let one = F128::from_raw(1);
    point.iter().enumerate().fold(one, |product, (k, &r)| {
        product * if (index >> k) & 1 == 1 { r } else { r + one }
    })
}
