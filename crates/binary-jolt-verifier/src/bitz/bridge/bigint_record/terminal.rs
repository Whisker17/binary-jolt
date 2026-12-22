//! One opening per direct digit and one for the combined mirror and padding read.

use super::super::bigint_record::BigintRecordReduction;
use super::super::weights::{weighted_prefix_mass, Omega};
use super::{failure, prefix_mass, PointerCertificate, PointerRelation};
use crate::points::eq;
use crate::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_arith::family::pointer::packed::RecordRects;
use binary_jolt_arith::family::pointer::Pointer;
use jolt_field::{One, F128};
use jolt_verifier::VerifierError;

impl PointerCertificate {
    pub fn bigint(
        pointer: &Pointer,
        rects: RecordRects,
        live: u32,
        cycle: &[F128],
        tau: Vec<F128>,
        coefficients: &[F128],
    ) -> Result<Self, VerifierError> {
        let capacity = rects.ranks();
        let log = BigintRecordReduction::record_log(
            u32::try_from(capacity).map_err(|_| failure("bigint capacity overflow"))?,
            live,
        )?;
        if tau.len() != log {
            return Err(failure("bigint certificate point dimension"));
        }
        Ok(Self {
            rects,
            live: live as usize,
            relation: PointerRelation::new(pointer, cycle, coefficients)?,
            tau,
        })
    }

    fn split_bigint<'a>(
        &self,
        point: &[F128],
        values: &'a [F128],
    ) -> Result<(&'a [F128], F128), VerifierError> {
        let (&combined, digits) = values
            .split_last()
            .ok_or_else(|| failure("missing bigint terminal"))?;
        if point.len() != self.tau.len() || digits.len() != self.relation.factor.reads().len() {
            return Err(failure("bigint terminal dimensions"));
        }
        Ok((digits, combined))
    }

    /// The membership mask and the digit product are separate multilinear extensions.
    pub fn bigint_terminal(
        &self,
        point: &[F128],
        values: &[F128],
        membership: &Omega,
        bits: &[F128],
        coverage: F128,
    ) -> Result<F128, VerifierError> {
        let (digits, combined) = self.split_bigint(point, values)?;
        let mut weight = coverage * prefix_mass(point, self.live)?;
        for tensor in membership.table_tensors() {
            if tensor.start() != 0 || tensor.low_log() != 0 || tensor.point().len() != point.len() {
                return Err(failure("expected full-domain bigint membership"));
            }
            let scalar = tensor.membership_factor(bits)?;
            weight += scalar * weighted_prefix_mass(tensor.point(), point, self.live)?;
        }
        let equality = eq(&self.tau, point).map_err(|e| failure(e.to_string()))?;
        Ok(digits.iter().fold(weight, |product, &d| product * d)
            + equality * (self.relation.mirror.constant() + combined))
    }

    /// Convert folded direct, mirror and padding reads to the wire order D then J.
    pub fn bigint_outputs(
        &self,
        point: &[F128],
        folded: &[F128],
    ) -> Result<Vec<F128>, VerifierError> {
        if point.len() != self.tau.len() {
            return Err(failure("bigint terminal point dimension"));
        }
        let digits = folded
            .get(..self.relation.factor.reads().len())
            .ok_or_else(|| failure("missing direct digits"))?;
        let mut values = Vec::with_capacity(digits.len() + 1);
        values.extend_from_slice(digits);
        values.push(
            self.relation
                .residual(folded, prefix_mass(point, self.live)?)?
                + self.relation.mirror.constant(),
        );
        Ok(values)
    }

    /// Keep all declared spans even if a digit or the padding multiplier vanishes.
    pub fn bigint_claims(
        &self,
        point: &[F128],
        values: &[F128],
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        self.bigint_claims_with(point, values, false)
    }

    pub(in crate::bitz::bridge) fn bigint_claims_with(
        &self,
        point: &[F128],
        values: &[F128],
        fused: bool,
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        let (digits, combined) = self.split_bigint(point, values)?;
        let relation = &self.relation;
        let (padding, mirrors) = relation
            .mirror
            .reads()
            .split_last()
            .ok_or_else(|| failure("missing padding read"))?;
        let dead = F128::one() + prefix_mass(point, self.live)?;
        let mut weights = relation
            .indicator_weights(padding)?
            .iter()
            .map(|&w| dead * w)
            .collect::<Vec<_>>();
        let mut value = combined + dead * padding.constant();
        let mut mirrors = mirrors.iter();
        for (beta, &digit) in relation.mirror.coefficients().iter().zip(digits) {
            let Some(beta) = beta.mirror else { continue };
            let mirror = mirrors
                .next()
                .ok_or_else(|| failure("missing bigint mirror"))?;
            let factor = beta * digit;
            value += factor * mirror.constant();
            let (first, local) = mirror.stored_weights();
            let start = first
                .checked_sub(relation.indicators.start)
                .ok_or_else(|| failure("invalid mirror offset"))?;
            let target = weights
                .get_mut(start..start + local.len())
                .ok_or_else(|| failure("invalid mirror width"))?;
            for (w, &coefficient) in target.iter_mut().zip(local) {
                *w += factor * coefficient;
            }
        }
        if mirrors.next().is_some() {
            return Err(failure("extra bigint mirror"));
        }
        let direct = relation
            .factor
            .reads()
            .iter()
            .zip(digits)
            .map(|(read, &digit)| {
                let (first, weights) = read.stored_weights();
                (first, weights, digit + read.constant())
            });
        self.linear_claims(
            point,
            fused,
            direct.chain(std::iter::once((
                relation.indicators.start,
                weights.as_slice(),
                value,
            ))),
        )
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed terminal fixtures"
)]
mod tests {
    use super::*;
    use crate::bitz::bigint::pointer::BigintPointer;
    use crate::bitz::bridge::weights::{OmegaTensor, WORD_BITS};
    use crate::points::eq_index;
    use crate::stages::link::pointer::MirrorCoefficients;
    use binary_jolt_arith::family::{capacity::spans, segments::Rect};
    use jolt_field::Zero;

    // keep: (e) Verify affine constants and reject each changed opening, including on dead spans.
    #[test]
    fn bigint_digit_and_combined_claims_open_reserved_spans() {
        let pointer = BigintPointer::geometry(25).unwrap();
        assert_eq!(BigintRecordReduction::claim_count_for(&pointer), 9);
        let fields = |n: usize, seed: u128| {
            (0..n)
                .map(|i| F128::from_raw(seed + i as u128))
                .collect::<Vec<_>>()
        };
        for (capacity, live) in [(1, 1), (4, 4), (13, 9), (12, 3), (4, 0), (18, 17)] {
            let shape = BigintRecordReduction::shape_for(capacity, live, &pointer).unwrap();
            assert_eq!(shape.relation().masked_degree(), 9);
            let mut rects = Vec::new();
            let mut column = 0;
            for width in spans(pointer.committed_bits() as u64) {
                let mut row = 0;
                for height in spans(u64::from(capacity)) {
                    rects.push(Rect {
                        column,
                        row,
                        log_columns: width,
                        log_rows: height,
                    });
                    row += 1 << height;
                }
                column += 1 << width;
            }
            let rects = pointer.pointer_rects(&rects, capacity.into()).unwrap();
            let rho = fields(shape.log_records(), 13);
            let tau = fields(shape.log_records(), 27);
            let certificate = PointerCertificate::bigint(
                &pointer,
                rects.clone(),
                live,
                &fields(25, 71),
                fields(shape.log_records(), 95),
                &fields(MirrorCoefficients::affine_draws(pointer.widths()), 51),
            )
            .unwrap();
            let mut cells = Vec::new();
            let mut folded = vec![F128::zero(); certificate.relation.layout.aux_columns()];
            for rank in 0..live {
                for (i, bit) in pointer
                    .indicators(rank as u64)
                    .unwrap()
                    .into_iter()
                    .enumerate()
                {
                    if bit {
                        cells.push(rects.cell(rank.into(), i as u64).unwrap());
                        folded[certificate.relation.indicators.start + i] +=
                            eq_index(&rho, rank as usize).unwrap();
                    }
                }
            }
            let mut reads = certificate
                .relation
                .reads()
                .map(|r| r.evaluate(&folded).unwrap())
                .collect::<Vec<_>>();
            let values = certificate.bigint_outputs(&rho, &reads).unwrap();
            assert_eq!(values.len() * 16, 144);
            let opened = |claim: &TensorClaim| {
                cells
                    .iter()
                    .map(|&(c, r)| claim.lifted_at_cell(c, r))
                    .sum::<F128>()
            };
            let claims = certificate.bigint_claims(&rho, &values).unwrap();
            assert_eq!(claims.len(), 9);
            for (i, claim) in claims.iter().enumerate() {
                assert_eq!(opened(claim), claim.value);
                let mut wrong = values.clone();
                wrong[i] += F128::one();
                let changed = certificate.bigint_claims(&rho, &wrong).unwrap();
                assert_ne!(opened(&changed[i]), changed[i].value);
            }
            let bits = fields(WORD_BITS, 37);
            let membership = Omega::tensors(vec![
                OmegaTensor::scalar_window(0, tau.clone()).unwrap(),
                OmegaTensor::packed_word_window(0, tau.clone())
                    .unwrap()
                    .scaled(F128::from_raw(11)),
            ])
            .unwrap();
            let bit_factor = membership
                .table_tensors()
                .iter()
                .map(|tensor| tensor.fold_bits(&bits).unwrap()[0])
                .sum::<F128>();
            let coverage = F128::from_raw(177);
            let weight = (0..live as usize)
                .map(|i| {
                    eq_index(&rho, i).unwrap()
                        * (bit_factor * eq_index(&tau, i).unwrap() + coverage)
                })
                .sum::<F128>();
            let expected = shape
                .relation()
                .masked_terminal(weight, &values[..8])
                .unwrap()
                + certificate.terminal(&rho, &reads).unwrap();
            assert_eq!(
                certificate
                    .bigint_terminal(&rho, &values, &membership, &bits, coverage)
                    .unwrap(),
                expected
            );
            for rank in live..capacity {
                let vertex = (0..rho.len())
                    .map(|bit| F128::from_raw(u128::from((rank >> bit) & 1)))
                    .collect::<Vec<_>>();
                let mut corrupt = vec![F128::zero(); folded.len()];
                corrupt[certificate.relation.indicators.start] = F128::one();
                let reads = certificate
                    .relation
                    .reads()
                    .map(|r| r.evaluate(&corrupt).unwrap())
                    .collect::<Vec<_>>();
                let changed = certificate.bigint_outputs(&vertex, &reads).unwrap();
                assert_ne!(
                    certificate
                        .bigint_terminal(&vertex, &changed, &membership, &bits, coverage)
                        .unwrap(),
                    F128::zero()
                );
            }
            if capacity == live {
                *reads.last_mut().unwrap() += F128::one();
                assert_eq!(certificate.bigint_outputs(&rho, &reads).unwrap(), values);
            }
        }
    }
}
