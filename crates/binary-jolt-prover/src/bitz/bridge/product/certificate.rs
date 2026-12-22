use crate::bitz::bridge::certificate::CertificateTables;
use crate::bitz::bridge::failure;
use crate::stages::hosted::device::{BridgeCertificateSpec, CertificateFactor};
use binary_jolt_kernels::round::eq::{bind_eq, eq_round};
use binary_jolt_kernels::round::{bind_pair, multiply_linear, quadratic, recipe, BinaryField};
use binary_jolt_verifier::bitz::bridge::records::RecordRelation;
use binary_jolt_verifier::stages::link::record::ProductTerm;
use jolt_field::{Accumulator, F128Accumulator, One, Zero, F128};
use jolt_poly::{
    bind_prefix_in_place, BindingOrder, GruenSplitEqPolynomial, PointRef, UnivariatePoly,
};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::VerifierError;
use rayon::prelude::*;
use std::cmp::Ordering;

const COEFFICIENTS: usize = RecordRelation::MAX_DEGREE + 1;

pub(in crate::bitz::bridge) struct CertificateRounds {
    tables: Vec<CertificateFactor>,
    tau: Vec<F128>,
    mirror: MirrorProduct,
    default_residual: F128,
    rounds: usize,
    equality: GruenSplitEqPolynomial<F128>,
    live: usize,
    live_boundary: F128,
    digits: usize,
    degree: usize,
}

struct MirrorProduct {
    constant: F128,
    linear: Vec<(F128, usize)>,
    quadratic: Vec<(F128, usize, usize)>,
}

impl MirrorProduct {
    fn new(terms: Vec<ProductTerm>, live_factor: usize) -> Result<Self, VerifierError> {
        let mut plan = Self {
            constant: F128::zero(),
            linear: Vec::new(),
            quadratic: Vec::new(),
        };
        for ProductTerm {
            coefficient,
            factors,
        } in terms
        {
            if factors.first() != Some(&0)
                || factors.iter().skip(1).any(|&i| i == 0 || i > live_factor)
            {
                return Err(failure("pointer mirror has an invalid factor"));
            }
            match factors.as_slice() {
                [_] => plan.constant += coefficient,
                [_, factor] => plan.linear.push((coefficient, *factor)),
                [_, left, right] => plan.quadratic.push((coefficient, *left, *right)),
                _ => return Err(failure("pointer mirror residual exceeds degree two")),
            }
        }
        Ok(plan)
    }

    fn coefficients(&self, linear: impl Fn(usize) -> [F128; 2]) -> [F128; 3] {
        let mut residual = [F128Accumulator::default(); 3];
        for &(scale, factor) in &self.linear {
            for (sum, value) in residual.iter_mut().zip(linear(factor)) {
                sum.fmadd(scale, value);
            }
        }
        for &(scale, left, right) in &self.quadratic {
            let a = linear(left);
            let b = linear(right);
            if a[1].is_zero() && b[1].is_zero() {
                residual[0].fmadd(scale, a[0] * b[0]);
                continue;
            }
            for (sum, value) in residual.iter_mut().zip(quadratic(a, b)) {
                sum.fmadd(scale, value);
            }
        }
        let [a, b, c] = residual.map(Accumulator::reduce);
        [a + self.constant, b, c]
    }
}

impl CertificateRounds {
    pub(in crate::bitz::bridge) fn new(
        CertificateTables { tables, terms }: CertificateTables,
        relation: RecordRelation,
        tau: &[F128],
        live: usize,
    ) -> Result<Self, VerifierError> {
        let length = u32::try_from(tau.len())
            .ok()
            .and_then(|rounds| 1_usize.checked_shl(rounds))
            .ok_or_else(|| failure("invalid certificate record domain"))?;
        let stored = tables.first().map_or(0, |table| table.values.len());
        if stored == 0
            || stored < live
            || stored > length
            || tables.iter().any(|table| table.values.len() != stored)
        {
            return Err(failure("invalid certificate table bank"));
        }
        let digits = relation.digits().len();
        let live_factor = tables.len();
        if digits >= live_factor {
            return Err(failure(
                "certificate digit overlaps or exceeds its table bank",
            ));
        }
        let mirror = MirrorProduct::new(terms, live_factor)?;
        let [default_residual, ..] = mirror.coefficients(|factor| {
            let value = if factor == live_factor {
                F128::zero()
            } else {
                tables[factor - 1].default
            };
            [value, F128::zero()]
        });
        Ok(Self {
            tau: tau.to_vec(),
            mirror,
            default_residual,
            rounds: tau.len(),
            equality: GruenSplitEqPolynomial::new(
                &PointRef::low_to_high(tau),
                BindingOrder::LowToHigh,
            ),
            live,
            live_boundary: F128::zero(),
            digits,
            degree: relation.masked_degree(),
            tables,
        })
    }

    pub(in crate::bitz::bridge) fn device_spec(&self) -> BridgeCertificateSpec<'_> {
        BridgeCertificateSpec {
            tables: &self.tables,
            tau: &self.tau,
            live: self.live,
            digits: self.digits,
            mirror_constant: self.mirror.constant,
            mirror_linear: &self.mirror.linear,
            mirror_quadratic: &self.mirror.quadratic,
        }
    }

    pub(in crate::bitz::bridge) fn read_values(&self) -> Vec<F128> {
        self.tables[..self.tables.len() - 1]
            .iter()
            .map(|table| table.values[0])
            .collect()
    }

    /// J is the nonconstant part of the same mirror polynomial used in the rounds.
    pub(in crate::bitz::bridge) fn bigint_values(&self) -> Vec<F128> {
        let value = |factor: usize| {
            if factor == self.tables.len() {
                self.live_at(0)
            } else {
                self.tables[factor - 1].values[0]
            }
        };
        let mut combined = F128Accumulator::default();
        for &(scale, factor) in &self.mirror.linear {
            combined.fmadd(scale, value(factor));
        }
        for &(scale, left, right) in &self.mirror.quadratic {
            combined.fmadd(scale, value(left) * value(right));
        }
        let mut outputs = Vec::with_capacity(self.digits + 1);
        outputs.extend((1..=self.digits).map(value));
        outputs.push(combined.reduce());
        outputs
    }

    fn live_at(&self, index: usize) -> F128 {
        match index.cmp(&self.live) {
            Ordering::Less => F128::one(),
            Ordering::Equal => self.live_boundary,
            Ordering::Greater => F128::zero(),
        }
    }

    fn bind(&mut self, challenge: F128) -> Result<(), SumcheckError<F128>> {
        // Binding the low bit leaves a prefix of full rows and at most one
        // partially live row, whose two inputs depend on the prefix parity.
        self.live_boundary = if self.live.is_multiple_of(2) {
            bind_pair(self.live_boundary, F128::zero(), challenge)
        } else {
            bind_pair(F128::one(), self.live_boundary, challenge)
        };
        self.live /= 2;
        bind_eq(&mut self.equality, challenge)?;
        bind_columns(&mut self.tables, challenge);
        Ok(())
    }

    fn message(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let active = eq_round(&self.equality)?;
        let live_factor = self.tables.len();
        let weight = &self.tables[live_factor - 1];
        let pairs = weight.values.len().div_ceil(2);
        let (mut coefficients, mut mirror) = self.equality.par_fold_out_in_prefix(
            pairs,
            || ([F128::zero(); COEFFICIENTS], [F128::zero(); 3]),
            |(sum, mirror), pair, _, equality| {
                if !equality.is_zero() {
                    let residual = self.mirror.coefficients(|factor| {
                        if factor == live_factor {
                            recipe::linear(
                                &BinaryField,
                                [self.live_at(2 * pair), self.live_at(2 * pair + 1)],
                            )
                        } else {
                            self.tables[factor - 1].linear(pair)
                        }
                    });
                    for (slot, coefficient) in mirror.iter_mut().zip(residual) {
                        *slot += equality * coefficient;
                    }
                }

                let weight = weight.linear(pair);
                if weight.iter().all(Zero::is_zero) {
                    return;
                }
                add_weighted_product(sum, weight, &self.tables[..self.digits], pair);
            },
            |_, equality, (sum, mirror)| (sum, mirror.map(|value| value * equality)),
            |(mut left, mut mirror), (right, other_mirror)| {
                for (slot, coefficient) in left
                    .iter_mut()
                    .chain(&mut mirror)
                    .zip(right.into_iter().chain(other_mirror))
                {
                    *slot += coefficient;
                }
                (left, mirror)
            },
        );
        // Each omitted pair has the same residual and zero record weight.
        // Only its still-unbound equality coordinates vary.
        if !self.default_residual.is_zero() {
            mirror[0] += self.equality.suffix_weight(pairs) * self.default_residual;
        }
        for (slot, coefficient) in coefficients
            .iter_mut()
            .zip(active.gruen_mul(&mirror).into_coefficients())
        {
            *slot += coefficient;
        }
        Ok(coefficients[..=self.degree].to_vec())
    }
}

fn bind_columns(tables: &mut [CertificateFactor], challenge: F128) {
    let bind = |table: &mut CertificateFactor| {
        let _ = bind_prefix_in_place(&mut table.values, challenge, table.default);
    };
    // The early waves of each in-place bind are too short to split by row.
    if tables.first().is_some_and(|t| t.values.len() >= 1 << 14) {
        tables.par_iter_mut().for_each(bind);
    } else {
        tables.iter_mut().for_each(bind);
    }
}

/// Adjacent records often agree on the high pointer digits. A digit with
/// equal endpoints scales the product without increasing its degree.
fn add_weighted_product(
    sum: &mut [F128; COEFFICIENTS],
    mut weight: [F128; 2],
    digits: &[CertificateFactor],
    pair: usize,
) {
    let mut remaining = digits;
    let mut scale = F128::one();
    while let Some((high, lower)) = remaining.split_last() {
        let [constant, slope] = high.linear(pair);
        if !slope.is_zero() {
            break;
        }
        scale *= constant;
        remaining = lower;
    }
    if remaining.len() != digits.len() {
        weight = weight.map(|value| value * scale);
    }
    let Some((first, rest)) = remaining.split_first() else {
        sum[0] += weight[0];
        sum[1] += weight[1];
        return;
    };
    let base = quadratic(weight, first.linear(pair));
    if rest.is_empty() {
        for (slot, coefficient) in sum.iter_mut().zip(base) {
            *slot += coefficient;
        }
        return;
    }
    let mut product = [F128::zero(); COEFFICIENTS];
    product[..3].copy_from_slice(&base);
    for (index, digit) in rest.iter().enumerate() {
        multiply_linear(&mut product[..index + 4], digit.linear(pair));
    }
    for (slot, coefficient) in sum.iter_mut().zip(&product[..remaining.len() + 2]) {
        *slot += *coefficient;
    }
}

impl CertificateFactor {
    fn linear(&self, pair: usize) -> [F128; 2] {
        let low = 2 * pair;
        recipe::linear(
            &BinaryField,
            [
                self.values[low],
                self.values.get(low + 1).copied().unwrap_or(self.default),
            ],
        )
    }
}

impl ProveRounds<F128> for CertificateRounds {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        Ok(UnivariatePoly::new(self.message()?))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.bind(bind)
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "the fixture has valid certificate geometry"
    )]

    use super::*;
    use binary_jolt_verifier::points::eq_index;

    // keep: (c) the weighted product agrees at more nodes than its maximum degree.
    #[test]
    fn constant_digit_suffixes_preserve_the_round_polynomial() {
        let weight = [F128::from_raw(7), F128::from_raw(11)];
        for varying in 0..=RecordRelation::MAX_DIGITS {
            let digits = (0..RecordRelation::MAX_DIGITS)
                .map(|i| {
                    let low = F128::from_raw((i + 3) as u128);
                    CertificateFactor {
                        values: vec![low],
                        default: if i < varying { low + F128::one() } else { low },
                    }
                })
                .collect::<Vec<_>>();
            let mut sum = [F128::zero(); COEFFICIENTS];
            add_weighted_product(&mut sum, weight, &digits, 0);
            let product = UnivariatePoly::new(sum.to_vec());
            for x in (0..COEFFICIENTS as u128).map(F128::from_raw) {
                let expected = digits.iter().fold(weight[0] + x * weight[1], |v, d| {
                    v * bind_pair(d.values[0], d.default, x)
                });
                assert_eq!(product.evaluate(x), expected);
            }
        }
    }

    // keep: (c) each column binds against its own omitted suffix at the parallel threshold.
    #[test]
    fn column_binds_match_dense_pairs() {
        let x = F128::from_raw(13);
        for stored in [0, 1, 16383, 16384, 16385] {
            let mut tables = [1, 2, 3].map(|i| CertificateFactor {
                values: (0..stored).map(|row| F128::from_raw(i * row)).collect(),
                default: F128::from_raw(i + 11),
            });
            let expected = tables.each_ref().map(|table| {
                table
                    .values
                    .chunks(2)
                    .map(|pair| {
                        bind_pair(pair[0], pair.get(1).copied().unwrap_or(table.default), x)
                    })
                    .collect::<Vec<_>>()
            });
            bind_columns(&mut tables, x);
            assert_eq!(tables.map(|table| table.values), expected);
        }
    }

    // keep: (c) a dense oracle checks every round with a constant omitted suffix.
    #[test]
    fn collapsed_certificate_rounds_match_the_dense_polynomial() {
        let logs = 4;
        let records = 1 << logs;
        let live = 5;
        let stored = 7;
        let raw = |column: usize, row: usize| {
            F128::from_raw(1_000_003_u128.wrapping_pow((1 + records * column + row) as u32))
        };
        let one = F128::one();
        let tau = (0..logs).map(|i| raw(0, i)).collect::<Vec<_>>();
        let mut tables = (0..8)
            .map(|column| (0..records).map(|row| raw(column, row)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        tables[0] = (0..records)
            .map(|row| eq_index(&tau, row).unwrap())
            .collect();
        for (column, table) in tables.iter_mut().enumerate().take(6).skip(1) {
            table[stored..].fill(raw(column, stored));
        }
        // A constant mirror pair and a pair with just one constant factor.
        for column in [1, 2, 4] {
            tables[column][1] = tables[column][0];
        }
        tables[6] = (0..records)
            .map(|row| F128::from_raw(u128::from(row < live)))
            .collect();
        tables[7][live..].fill(F128::zero());
        let scale = raw(8, 0);
        let beta = [raw(8, 1), raw(8, 2)];
        let plan = CertificateTables {
            tables: [1, 2, 3, 4, 5, 7]
                .into_iter()
                .map(|column| CertificateFactor {
                    values: tables[column][..stored].to_vec(),
                    default: tables[column][stored],
                })
                .collect(),
            terms: vec![
                ProductTerm {
                    coefficient: beta[0],
                    factors: vec![0, 1, 3],
                },
                ProductTerm {
                    coefficient: beta[1],
                    factors: vec![0, 2, 4],
                },
                ProductTerm {
                    coefficient: scale,
                    factors: vec![0],
                },
                ProductTerm {
                    coefficient: one,
                    factors: vec![0, 5],
                },
                ProductTerm {
                    coefficient: one,
                    factors: vec![0, 5, 6],
                },
            ],
        };
        let mut rounds =
            CertificateRounds::new(plan, RecordRelation::new(2).unwrap(), &tau, live).unwrap();

        let evaluate = |column: usize, point: &[F128]| {
            tables[column]
                .iter()
                .enumerate()
                .map(|(row, &value)| value * eq_index(point, row).unwrap())
                .sum::<F128>()
        };
        let mut prefix = Vec::new();
        let mut bind = None;
        for round in 0..logs {
            let message = rounds.prove_round(bind, round, F128::zero()).unwrap();
            for node in [F128::zero(), one, raw(9, 0), raw(9, 1), raw(9, 2)] {
                let after = logs - round - 1;
                let expected = (0..1 << after)
                    .map(|suffix| {
                        let point = prefix
                            .iter()
                            .copied()
                            .chain(std::iter::once(node))
                            .chain(
                                (0..after)
                                    .map(|bit| F128::from_raw((suffix >> bit & 1) as u128)),
                            )
                            .collect::<Vec<_>>();
                        let [eq, first, second, first_mirror, second_mirror, padding, live, weight] =
                            std::array::from_fn(|column| evaluate(column, &point));
                        eq * (scale + beta[0] * first * first_mirror
                            + beta[1] * second * second_mirror
                            + (one + live) * padding)
                            + weight * first * second
                    })
                    .sum::<F128>();
                assert_eq!(message.evaluate(node), expected);
            }
            let challenge = raw(10, round);
            prefix.push(challenge);
            bind = Some(challenge);
        }
        rounds.finish_rounds(bind.unwrap()).unwrap();
        let wire_reads = (1..=5)
            .map(|column| evaluate(column, &prefix))
            .collect::<Vec<_>>();
        assert_eq!(rounds.read_values(), wire_reads);
    }

    #[test]
    fn certificate_rejects_digit_aliases_with_live_or_weight() {
        for columns in [0, 1] {
            let rounds = CertificateRounds::new(
                CertificateTables {
                    tables: (0..columns)
                        .map(|_| CertificateFactor {
                            values: vec![F128::zero(); 2],
                            default: F128::zero(),
                        })
                        .collect(),
                    terms: vec![ProductTerm {
                        coefficient: F128::one(),
                        factors: vec![0],
                    }],
                },
                RecordRelation::new(1).unwrap(),
                &[F128::one()],
                1,
            );
            assert!(rounds.is_err());
        }
    }
}
