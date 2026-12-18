//! Public Fq coefficient tensors of the recursive BitZ levels.

use super::plan::PARTIAL_ROW_LOG;
use binary_jolt_integer::{ProofPrime, Residue};
use std::ops::Range;

/// `prod_v factors[v][bit_v(s)]` at index s, coordinate 0 lowest. The first
/// level's tensor is `eq_Fq(r, .)`; each later level's comes from
/// [`Self::next_level`], so the verifier never trusts a later row structure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoefficientTensor<'q> {
    factors: Vec<[Residue<'q>; 2]>,
}

impl<'q> CoefficientTensor<'q> {
    pub fn new(factors: Vec<[Residue<'q>; 2]>) -> Self {
        Self { factors }
    }

    pub fn factors(&self) -> &[[Residue<'q>; 2]] {
        &self.factors
    }

    pub fn len_log(&self) -> usize {
        self.factors.len()
    }

    /// Entries over the coordinates `range`, low coordinate first; an empty
    /// range gives the single entry one. The first factor supplies the first
    /// two entries. Each further factor `(1, f)` or `(1 - f, f)` costs one
    /// product per new entry.
    pub fn table(&self, prime: &ProofPrime<'q>, range: Range<usize>) -> Vec<Residue<'q>> {
        self.table_with(
            prime,
            range,
            |residue| residue,
            |left, right| prime.mul(left, right),
            |left, right| prime.sub(left, right),
        )
    }

    pub(super) fn canonical_table(&self, prime: &ProofPrime<'q>, range: Range<usize>) -> Vec<u128> {
        let q = prime.modulus().value();
        self.table_with(
            prime,
            range,
            |residue| prime.to_canonical(residue),
            |left, right| prime.mul_integer_to_canonical(left, right),
            |left, right| {
                if left >= right {
                    left - right
                } else {
                    q - (right - left)
                }
            },
        )
    }

    #[inline(always)]
    #[expect(
        clippy::indexing_slicing,
        reason = "the loop splits the pre-allocated power-of-two table at each doubling step"
    )]
    fn table_with<R: Copy>(
        &self,
        prime: &ProofPrime<'q>,
        range: Range<usize>,
        lift: impl Fn(Residue<'q>) -> R,
        mul: impl Fn(R, Residue<'q>) -> R,
        sub: impl Fn(R, R) -> R,
    ) -> Vec<R> {
        let one = prime.one();
        let factors = self.factors.get(range).unwrap_or_default();
        let Some((&first, remaining)) = factors.split_first() else {
            return vec![lift(one)];
        };
        let mut table = vec![lift(prime.zero()); 1 << factors.len()];
        table[0] = lift(first[0]);
        table[1] = lift(first[1]);
        let mut len = 2;
        for &[low, high] in remaining {
            let (existing, next) = table[..2 * len].split_at_mut(len);
            if low == one {
                for (src, dst) in existing.iter().zip(next) {
                    *dst = mul(*src, high);
                }
            } else if prime.add(low, high) == one {
                for (src, dst) in existing.iter_mut().zip(next) {
                    let entry = *src;
                    let low_entry = mul(entry, low);
                    *src = low_entry;
                    *dst = sub(entry, low_entry);
                }
            } else {
                for (src, dst) in existing.iter_mut().zip(next) {
                    let entry = *src;
                    *src = mul(entry, low);
                    *dst = mul(entry, high);
                }
            }
            len *= 2;
        }
        table
    }

    /// `(1,2) (x) (1,2^2) (x) ... (x) (1,2^64) (x) c`: the coefficients of the
    /// partial bits `t_kj`, `T_j = sum_k 2^k t_kj`, of a level with row
    /// exponent `row_log`.
    pub fn next_level(&self, prime: &ProofPrime<'q>, row_log: usize) -> Self {
        let doubling =
            (0..PARTIAL_ROW_LOG).map(|v| [prime.one(), prime.reduce_u128(1u128 << (1u32 << v))]);
        let columns = self.factors.get(row_log..).unwrap_or_default();
        Self {
            factors: doubling.chain(columns.iter().copied()).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CoefficientTensor;
    use binary_jolt_integer::with_modulus;

    // keep: (c) canonical tensor entries match the defining coordinate products
    #[test]
    #[expect(clippy::unwrap_used, reason = "the test uses a fixed odd modulus")]
    fn canonical_table_matches_coordinate_products() {
        let q = (1u128 << 64) + 13;
        let factors = [[3, 7], [1, 9], [q - 12, 13], [2, 5]];
        with_modulus(q, |prime| {
            let tensor = CoefficientTensor::new(
                factors
                    .into_iter()
                    .map(|factor| factor.map(|value| prime.reduce_u128(value)))
                    .collect(),
            );
            let table = tensor.canonical_table(&prime, 0..factors.len());
            assert_eq!(table.len(), 1 << factors.len());
            for (entry, value) in table.into_iter().enumerate() {
                let product = factors
                    .into_iter()
                    .enumerate()
                    .map(|(bit, [low, high])| if entry >> bit & 1 == 0 { low } else { high })
                    .product::<u128>();
                assert_eq!(value, product % q);
            }
            assert_eq!(tensor.canonical_table(&prime, 0..0), [1]);
        })
        .unwrap();
    }
}
