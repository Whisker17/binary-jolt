//! Degree-2 rounds of `Σ_x Σ_k c_k A_k(x) B_k(x)` over dense multilinear
//! tables, bound low to high. Production uses this kernel for the
//! `router.slots` prefix. Tests and standalone benchmarks also use it for
//! dense polynomial diagnostics; native cycle rounds use their shared owner.
//!
//! Each round accumulates, per pair, `Σ A_k(0)B_k(0)` and
//! `Σ (A_k(0)+A_k(1))(B_k(0)+B_k(1))` in an `F128Accumulator`, applies the
//! coefficients `c_k` to the two reduced sums, and takes the linear
//! coefficient from the running claim: in characteristic two,
//! `p(0) + p(1) = c_1 + c_2`. From the second round on, binding the previous
//! challenge and accumulating the next sums are one pass over the tables.

use super::failure;
use binary_jolt_kernels::round::{pair_sums, recipe, BinaryField};
use jolt_field::{Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::VerifierError;
#[cfg(not(target_os = "zkvm"))]
use std::ops::Range;

/// The rounds of `Σ_k c_k A_k B_k` over in-place dense tables.
pub(super) struct PairRounds {
    tables: Vec<[Vec<F128>; 2]>,
    coefficients: Vec<F128>,
    rounds: usize,
}

impl PairRounds {
    pub(super) fn factors(&self) -> (&[[Vec<F128>; 2]], &[F128]) {
        (&self.tables, &self.coefficients)
    }

    /// Rejects a table not of length `2^rounds`, zero rounds, or a
    /// coefficient count other than the pair count.
    #[tracing::instrument(
        skip_all,
        name = "bitz.bridge.pair_tables",
        fields(pairs = tables.len(), log_rows = rounds)
    )]
    pub fn new(
        tables: Vec<[Vec<F128>; 2]>,
        coefficients: Vec<F128>,
        rounds: usize,
    ) -> Result<Self, VerifierError> {
        let length = u32::try_from(rounds)
            .ok()
            .and_then(|rounds| 1_usize.checked_shl(rounds))
            .filter(|_| rounds > 0)
            .ok_or_else(|| failure("a pair member has one to usize::BITS - 1 rounds"))?;
        if tables.iter().flatten().any(|table| table.len() != length) {
            return Err(failure("a pair table does not span the hypercube"));
        }
        if coefficients.len() != tables.len() {
            return Err(failure("one coefficient per pair"));
        }
        Ok(Self {
            tables,
            coefficients,
            rounds,
        })
    }

    /// `Σ_x Σ_k c_k A_k(x) B_k(x)` over the unbound tables.
    #[cfg(test)]
    pub fn sum(&self) -> F128 {
        self.tables
            .iter()
            .zip(&self.coefficients)
            .map(|([a, b], &coefficient)| {
                coefficient * a.iter().zip(b).map(|(&a, &b)| a * b).sum::<F128>()
            })
            .sum()
    }

    /// Every table's value once all rounds are bound, `A_0, B_0, A_1, …`.
    pub fn values(&self) -> Vec<F128> {
        self.tables
            .iter()
            .flatten()
            .map(|table| table.first().copied().unwrap_or_default())
            .collect()
    }

    /// `Σ_{k ∈ pairs} c_k A_k(r) B_k(r)` before the last bind, with `last`
    /// the last coordinate of `r`: each table still holds two values.
    #[cfg(not(target_os = "zkvm"))]
    pub fn last_round_sum(&self, pairs: Range<usize>, last: F128) -> Result<F128, VerifierError> {
        let at = |table: &[F128]| match table {
            [zero, one] => Ok(*zero + last * (*one - *zero)),
            _ => Err(failure("a pair table is not one round from bound")),
        };
        let tables = (self.tables.get(pairs.clone()))
            .ok_or_else(|| failure("an exit share names missing pairs"))?;
        let mut sum = F128::zero();
        for ([a, b], &coefficient) in tables.iter().zip(&self.coefficients[pairs]) {
            sum += coefficient * at(a)? * at(b)?;
        }
        Ok(sum)
    }

    /// One pass over every pair: binds `challenge`, if any, and returns the
    /// round's two sums, coefficients applied after reduction.
    fn pass(&mut self, challenge: Option<F128>) -> Result<[F128; 2], SumcheckError<F128>> {
        let mut sums = [F128::zero(); 2];
        for ([a, b], &coefficient) in self.tables.iter_mut().zip(&self.coefficients) {
            let pair = pair_sums(a, b, challenge).map_err(SumcheckError::backend)?;
            sums[0] += coefficient * pair[0];
            sums[1] += coefficient * pair[1];
        }
        Ok(sums)
    }
}

impl ProveRounds<F128> for PairRounds {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    /// `p(X) = c_0 + c_1 X + c_2 X²` with `c_0 = Σ c_k Σ A_k(0)B_k(0)`,
    /// `c_2 = Σ c_k Σ (A_k(0)+A_k(1))(B_k(0)+B_k(1))`, and `c_1` from
    /// `p(0) + p(1) = c_1 + c_2 = previous_claim`.
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let sums = self.pass(bind)?;
        Ok(UnivariatePoly::new(
            recipe::binary_attachment(&BinaryField, previous_claim, sums).to_vec(),
        ))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        let _ = self.pass(Some(bind))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests assert successful setup")]

    use super::*;
    use binary_jolt_verifier::points::equality_table;
    use jolt_field::One;

    fn table(seed: u128, length: usize) -> Vec<F128> {
        (0..length as u128)
            .map(|x| {
                F128::from_raw((seed ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
            })
            .collect()
    }

    /// Each message sums to the running claim, and the rounds reduce the
    /// hypercube sum to `Σ c_k Ã_k(r) B̃_k(r)` at the challenges, for tables
    /// short enough to bind on one thread and long enough to span blocks.
    #[test]
    fn the_rounds_reduce_to_the_pairs_of_extensions() {
        for rounds in [1, 3, 14] {
            let tables = (0..3_u128)
                .map(|k| [table(2 * k + 1, 1 << rounds), table(2 * k + 2, 1 << rounds)])
                .collect::<Vec<_>>();
            let coefficients = vec![F128::from_raw(5), F128::one(), F128::from_raw(0x77)];
            let mut prover = PairRounds::new(tables.clone(), coefficients.clone(), rounds).unwrap();
            let mut claim = prover.sum();
            let mut bind = None;
            let mut point = Vec::new();
            for round in 0..rounds {
                let message = prover.prove_round(bind, round, claim).unwrap();
                assert_eq!(message.coefficients().len(), 3);
                assert_eq!(
                    message.evaluate(F128::zero()) + message.evaluate(F128::one()),
                    claim
                );
                let challenge = F128::from_raw(0x1234_5678_9abc + round as u128);
                claim = message.evaluate(challenge);
                point.push(challenge);
                bind = Some(challenge);
            }
            prover.finish_rounds(bind.unwrap()).unwrap();
            let eq = equality_table(&point).unwrap();
            let extension =
                |table: &[F128]| table.iter().zip(&eq).map(|(&v, &w)| v * w).sum::<F128>();
            let values = tables
                .iter()
                .flatten()
                .map(|t| extension(t))
                .collect::<Vec<_>>();
            assert_eq!(prover.values(), values);
            let expected = coefficients
                .iter()
                .enumerate()
                .map(|(k, &c)| c * values[2 * k] * values[2 * k + 1])
                .sum::<F128>();
            assert_eq!(claim, expected);
        }
    }

    #[test]
    fn mismatched_tables_are_rejected() {
        let pair = [table(1, 4), table(2, 4)];
        assert!(PairRounds::new(vec![pair.clone()], vec![], 2).is_err());
        assert!(PairRounds::new(vec![pair.clone()], vec![F128::one()], 3).is_err());
        assert!(PairRounds::new(vec![[table(1, 1), table(2, 1)]], vec![F128::one()], 0).is_err());
    }
}
