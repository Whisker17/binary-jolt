use crate::ntt::Encoder;
use crate::parallel::MIN_TASK;
use binary_jolt_verifier::whir::challenge::ClaimCoefficients;
use binary_jolt_verifier::whir::error::{try_vec, WhirError, WhirPart};
use jolt_field::{One, Zero, F128};
use rayon::prelude::*;

/// One source's residual scale and sparse canonical transpose coefficients.
pub(crate) struct JoinSourceWeights<'a> {
    residual: F128,
    encoder: Encoder<'a>,
    positions: Vec<u64>,
    coefficients: Vec<F128>,
}

impl<'a> JoinSourceWeights<'a> {
    fn new(
        residual: F128,
        encoder: Encoder<'a>,
        positions: &[usize],
        coefficients: &mut ClaimCoefficients,
    ) -> Result<Self, WhirError> {
        if encoder.lanes() != 1 {
            return Err(WhirError::JoinFormatMismatch);
        }
        let mut checked = try_vec(WhirPart::Leaves, positions.len())?;
        let mut values = try_vec(WhirPart::FinalValues, positions.len())?;
        let mut previous = None;
        for &position in positions {
            if position >= encoder.code_positions() || previous.is_some_and(|old| old >= position) {
                return Err(WhirError::JoinFormatMismatch);
            }
            checked.push(
                u64::try_from(position).map_err(|_| WhirError::LengthOverflow {
                    part: WhirPart::Leaves,
                })?,
            );
            values.push(coefficients.next_query());
            previous = Some(position);
        }
        Ok(Self {
            residual,
            encoder,
            positions: checked,
            coefficients: values,
        })
    }

    pub(crate) fn add_to(&self, old: &mut [F128]) -> Result<(), WhirError> {
        if old.len() != self.encoder.message_len() {
            return Err(WhirError::JoinFormatMismatch);
        }
        let mut domain = try_vec(WhirPart::Leaves, self.encoder.code_len())?;
        domain.resize(self.encoder.code_len(), F128::zero());
        for (&position, &coefficient) in self.positions.iter().zip(&self.coefficients) {
            let position = usize::try_from(position).map_err(|_| WhirError::LengthOverflow {
                part: WhirPart::Leaves,
            })?;
            domain[position] = coefficient;
        }
        let induced = self.encoder.transpose(&mut domain)?;
        for (old, query) in old.iter_mut().zip(induced) {
            *old = *old * self.residual + query;
        }
        Ok(())
    }

    /// The source's encoder, positions and coefficients, for a backend that
    /// holds the old weight. Only a source with residual one has this form.
    pub(crate) fn into_sparse(self) -> Result<(Encoder<'a>, Vec<u64>, Vec<F128>), WhirError> {
        if self.residual != F128::one() {
            return Err(WhirError::JoinFormatMismatch);
        }
        Ok((self.encoder, self.positions, self.coefficients))
    }

    pub(crate) fn take_scale(&mut self) -> F128 {
        std::mem::replace(&mut self.residual, F128::one())
    }

    pub(crate) fn scale_and_split(
        self,
        old: &mut [F128],
    ) -> Result<(Encoder<'a>, Vec<u64>, Vec<F128>), WhirError> {
        if old.len() != self.encoder.message_len() {
            return Err(WhirError::JoinFormatMismatch);
        }
        old.par_iter_mut()
            .with_min_len(MIN_TASK)
            .for_each(|entry| *entry *= self.residual);
        Ok((self.encoder, self.positions, self.coefficients))
    }
}

pub(crate) fn join_source_weights<'a>(
    joined_message_len: usize,
    encoders: [Encoder<'a>; 2],
    positions: [&[usize]; 2],
    lambda: F128,
) -> Result<[JoinSourceWeights<'a>; 2], WhirError> {
    if encoders.iter().any(|encoder| {
        encoder
            .message_len()
            .checked_mul(2)
            .is_none_or(|len| len > joined_message_len)
    }) {
        return Err(WhirError::JoinFormatMismatch);
    }
    let mut coefficients = ClaimCoefficients::new(lambda);
    let _ = coefficients.next_query();
    let [trace, statics] = encoders;
    let [trace_positions, static_positions] = positions;
    Ok([
        JoinSourceWeights::new(F128::one(), trace, trace_positions, &mut coefficients)?,
        JoinSourceWeights::new(lambda, statics, static_positions, &mut coefficients)?,
    ])
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert checked protocol inputs")]
mod tests {
    use super::*;
    use binary_jolt_verifier::whir::code::{encode_by_definition, DomainTable};

    // keep: (c) sparse join weights against direct codeword evaluation
    #[test]
    fn join_sparse_weights_contract_against_direct_code_symbols() {
        let tables = [
            DomainTable::new(3, 5).unwrap(),
            DomainTable::new(2, 4).unwrap(),
        ];
        let positions: [&[usize]; 2] = [&[0, 7, 19, 31], &[2, 5, 11]];
        let messages: [Vec<_>; 2] = std::array::from_fn(|slice| {
            (0..(8 >> slice))
                .map(|z| {
                    F128::from_raw((1u128 << (65 + slice)) | (z as u128 * 29 + slice as u128 + 1))
                })
                .collect()
        });
        let old: [Vec<_>; 2] = std::array::from_fn(|slice| {
            (0..(8 >> slice))
                .map(|z| F128::from_raw((1u128 << (91 + slice)) | (z as u128 * 17 + 3)))
                .collect()
        });
        for lambda in [F128::zero(), F128::one(), F128::from_raw((1 << 113) | 7)] {
            let weights = join_source_weights(
                16,
                [
                    Encoder::new(&tables[0], 3, 5, 1).unwrap(),
                    Encoder::new(&tables[1], 2, 4, 1).unwrap(),
                ],
                positions,
                lambda,
            )
            .unwrap();
            let mut next = lambda * lambda;
            let mut expected = F128::zero();
            let mut actual = F128::zero();
            for (slice, source) in weights.into_iter().enumerate() {
                let residual = if slice == 0 { F128::one() } else { lambda };
                expected += residual
                    * messages[slice]
                        .iter()
                        .zip(&old[slice])
                        .map(|(&m, &w)| m * w)
                        .sum::<F128>();
                let code = encode_by_definition(
                    &messages[slice],
                    if slice == 0 { 3 } else { 2 },
                    if slice == 0 { 5 } else { 4 },
                    1,
                )
                .unwrap();
                for &position in positions[slice] {
                    expected += next * code[position];
                    next *= lambda;
                }
                let mut dense = old[slice].clone();
                source.add_to(&mut dense).unwrap();
                actual += messages[slice]
                    .iter()
                    .zip(dense)
                    .map(|(&m, w)| m * w)
                    .sum::<F128>();
            }
            assert_eq!(actual, expected);
        }
    }

    // keep: (b) both source orders require a joined message wide enough for each source
    #[test]
    fn join_weights_check_both_source_lengths() {
        let domain = DomainTable::new(3, 5).unwrap();
        for len in (0..=32).chain([usize::MAX]) {
            for [first, second] in [[2, 3], [3, 2]] {
                let encoders = [
                    Encoder::new(&domain, first, 5, 1).unwrap(),
                    Encoder::new(&domain, second, 5, 1).unwrap(),
                ];
                let result = join_source_weights(len, encoders, [&[], &[]], F128::one());
                if len < 16 {
                    assert!(matches!(result, Err(WhirError::JoinFormatMismatch)));
                } else {
                    assert!(result.is_ok());
                }
            }
        }
    }
}
