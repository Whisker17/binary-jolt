//! Equality tables and sparse query weights for the level interface.

#[cfg(test)]
use crate::commit::power;
use crate::measure::{self, Event, Phase};
use crate::ntt::Encoder;
use crate::parallel::{self, MIN_TASK};
use crate::sample::SampleWeight;
use binary_jolt_verifier::whir::challenge::ClaimCoefficients;
use binary_jolt_verifier::whir::code::DomainTable;
use binary_jolt_verifier::whir::error::{try_vec, WhirError, WhirPart};
use binary_jolt_verifier::whir::field::{OpeningElement, OpeningField};
use binary_jolt_verifier::whir::params::Level;
use jolt_field::{Accumulator, WithAccumulator};
use rayon::prelude::*;

type ProductAccumulator<F> = <F as WithAccumulator>::Accumulator;

/// The scaled equality table of `point`; a test oracle for the round folds.
#[cfg(test)]
pub(crate) fn equality_table<F: OpeningField>(point: &[F], scale: F) -> Result<Vec<F>, WhirError> {
    let len = power(WhirPart::FinalValues, point.len())?;
    let mut table = try_vec(WhirPart::FinalValues, len)?;
    table.resize(len, F::zero());
    equality_table_into(&mut table, point, scale)?;
    Ok(table)
}

/// Rebuilds a scaled table in its existing exact allocation.
#[cfg(test)]
fn equality_table_into<F: OpeningField>(
    table: &mut [F],
    point: &[F],
    scale: F,
) -> Result<(), WhirError> {
    let len = power(WhirPart::FinalValues, point.len())?;
    if table.len() != len {
        return Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: len,
            actual: table.len(),
        });
    }
    table[0] = scale;
    let mut width = 1;
    for coordinate in point {
        let (low, high) = table[..2 * width].split_at_mut(width);
        let expand = |(low, high): (&mut F, &mut F)| {
            *high = *low * *coordinate;
            *low += *high;
        };
        if parallel::enabled(width) {
            low.par_iter_mut()
                .zip(high.par_iter_mut())
                .with_min_len(MIN_TASK)
                .for_each(expand);
        } else {
            low.iter_mut().zip(high.iter_mut()).for_each(expand);
        }
        width *= 2;
    }
    Ok(())
}

/// `Σ message·weight`, the claim an honest message and weight satisfy.
#[cfg(test)]
pub(crate) fn inner_product<F: OpeningField>(message: &[F], weight: &[F]) -> Result<F, WhirError> {
    if message.len() != weight.len() {
        return Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: message.len(),
            actual: weight.len(),
        });
    }
    let accumulate = |mut sum: ProductAccumulator<F>, (&f, &w): (&F, &F)| {
        sum.fmadd(f, w);
        sum
    };
    let sum = if parallel::enabled(message.len()) {
        message
            .par_iter()
            .zip(weight.par_iter())
            .with_min_len(MIN_TASK)
            .fold(ProductAccumulator::<F>::default, accumulate)
            .reduce(ProductAccumulator::<F>::default, |mut a, b| {
                a.merge(b);
                a
            })
    } else {
        message
            .iter()
            .zip(weight.iter())
            .fold(ProductAccumulator::<F>::default(), accumulate)
    };
    Ok(sum.reduce())
}

/// Claims entering together at one level interface.
pub(crate) struct ClaimWeights<'a, F: OpeningField = OpeningElement> {
    /// Univariate sample weights, already scaled by `γ, γ^2, …`.
    pub(crate) samples: Vec<SampleWeight<F>>,
    pub(crate) lambda: F,
    pub(crate) previous: &'a Level,
    pub(crate) positions: &'a [usize],
}

struct SparseWeights<'a, 'p, F: OpeningField> {
    encoder: Encoder<'a, F>,
    positions: &'p [usize],
}

impl<'a, 'p, F: OpeningField> SparseWeights<'a, 'p, F> {
    fn new(encoder: Encoder<'a, F>, positions: &'p [usize]) -> Result<Self, WhirError> {
        if encoder.lanes() != 1 {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 1,
                actual: encoder.lanes(),
            });
        }
        let domain_len = encoder.code_positions();
        let mut last = None;
        for &position in positions {
            if position >= domain_len {
                return Err(WhirError::Shape {
                    part: WhirPart::Leaves,
                    expected: domain_len,
                    actual: position,
                });
            }
            if let Some(previous_position) = last {
                if position <= previous_position {
                    return Err(WhirError::Shape {
                        part: WhirPart::Leaves,
                        expected: previous_position + 1,
                        actual: position,
                    });
                }
            }
            last = Some(position);
        }
        Ok(Self { encoder, positions })
    }

    fn entries<'b>(
        &'b self,
        coefficients: &'b mut ClaimCoefficients<F>,
    ) -> impl Iterator<Item = (usize, F)> + 'b {
        self.positions
            .iter()
            .map(move |&position| (position, coefficients.next_query()))
    }

    fn transpose(&self, coefficients: &mut ClaimCoefficients<F>) -> Result<Vec<F>, WhirError> {
        let domain_len = self.encoder.code_len();
        let mut domain = try_vec(WhirPart::Leaves, domain_len)?;
        domain.resize(domain_len, F::zero());
        for (position, coefficient) in self.entries(coefficients) {
            domain[position] = coefficient;
        }
        self.encoder.transpose_sparse(domain, self.positions)
    }
}

/// An [`InductionPlan`]'s one-lane encoder, checked positions, scaled samples
/// and query coefficients.
pub(crate) type InductionParts<'table, 'claims, F> = (
    Encoder<'table, F>,
    &'claims [usize],
    Vec<SampleWeight<F>>,
    ClaimCoefficients<F>,
);

pub(crate) struct InductionPlan<'table, 'claims, F: OpeningField = OpeningElement> {
    sparse: SparseWeights<'table, 'claims, F>,
    samples: Vec<SampleWeight<F>>,
    coefficients: ClaimCoefficients<F>,
}

impl<'table, 'claims, F: OpeningField> InductionPlan<'table, 'claims, F> {
    pub(crate) fn new(
        table: &'table DomainTable<F>,
        claims: ClaimWeights<'claims, F>,
    ) -> Result<Self, WhirError> {
        let ClaimWeights {
            samples,
            lambda,
            previous,
            positions,
        } = claims;
        let sparse =
            SparseWeights::new(Encoder::new(table, previous.c, previous.d, 1)?, positions)?;
        let expected = sparse.encoder.message_len();
        for actual in samples.iter().map(SampleWeight::len) {
            if actual != expected {
                return Err(WhirError::Shape {
                    part: WhirPart::FinalValues,
                    expected,
                    actual,
                });
            }
        }
        Ok(Self {
            sparse,
            samples,
            coefficients: ClaimCoefficients::new(lambda),
        })
    }

    /// The one-lane encoder, the checked positions, the scaled samples and the
    /// query coefficients, for a backend that induces the weight it holds.
    pub(crate) fn into_parts(self) -> InductionParts<'table, 'claims, F> {
        (
            self.sparse.encoder,
            self.sparse.positions,
            self.samples,
            self.coefficients,
        )
    }

    /// One domain buffer feeds the transpose. The queries take `λ, λ^2, …`;
    /// the samples carry their own `γ` powers.
    pub(crate) fn add_to(
        self,
        weight: &mut [F],
        observer: &mut impl FnMut(Event),
    ) -> Result<(), WhirError> {
        let expected = self.sparse.encoder.message_len();
        if weight.len() != expected {
            return Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                expected,
                actual: weight.len(),
            });
        }
        let Self {
            sparse,
            samples,
            mut coefficients,
        } = self;
        let induced = measure::run(observer, Phase::InducedWeights, || {
            sparse.transpose(&mut coefficients)
        })?;
        measure::run(observer, Phase::EqualityAndSamples, || {
            let merge = |(index, (weight, &query)): (usize, (&mut F, &F))| {
                let mut sum = ProductAccumulator::<F>::default();
                for sample in &samples {
                    sample.add_at(index, &mut sum);
                }
                *weight += query + sum.reduce();
            };
            if parallel::enabled(weight.len()) {
                weight
                    .par_iter_mut()
                    .zip(induced.par_iter())
                    .enumerate()
                    .with_min_len(MIN_TASK)
                    .for_each(merge);
            } else {
                weight
                    .iter_mut()
                    .zip(induced.iter())
                    .enumerate()
                    .for_each(merge);
            }
            Ok(())
        })
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests assert supported table dimensions"
)]
mod tests {
    use super::{equality_table, inner_product, ClaimWeights, InductionPlan};
    use crate::measure::Event;
    use crate::open::test_support::packed;
    use crate::sample::SampleWeight;
    use binary_jolt_verifier::points::eq_index;
    use binary_jolt_verifier::whir::challenge::ClaimCoefficients;
    use binary_jolt_verifier::whir::code::{encode_by_definition, DomainTable};
    use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
    use binary_jolt_verifier::whir::params::{Level, LevelKind, Queries};
    use binary_jolt_verifier::whir::sample::sample_value;
    use jolt_field::{One, Zero, F128};

    fn word(raw: u64) -> F128 {
        packed([raw, 0])
    }

    fn level(k: usize, c: usize, d: usize, queries: Queries) -> Level {
        Level {
            grind_bits: None,
            fold_grind_bits: vec![None; k],
            next_batch_grind_bits: None,
            k,
            c,
            d,
            queries,
            kind: LevelKind::Exact,
            leaf_bytes: 16 << k,
        }
    }

    // keep: (c) equality table against ordered Boolean vertices
    #[test]
    fn scaled_equality_table_uses_low_variable_first_vertices() {
        let scale = packed([13, 14]);
        for n in 0..=14 {
            let point: Vec<_> = (0..n).map(|i| packed([27 + i, 28 + i])).collect();
            let table = equality_table(&point, scale).unwrap();
            assert_eq!(table.iter().copied().sum::<F128>(), scale);
            for (vertex, &value) in table.iter().enumerate() {
                assert_eq!(value, scale * eq_index(&point, vertex).unwrap());
            }
        }
        assert_eq!(
            equality_table(&[F128::one(); usize::BITS as usize], F128::one()),
            Err(WhirError::LengthOverflow {
                part: WhirPart::FinalValues
            })
        );
    }

    // keep: (c) induced weights contract to ordered opening claims
    #[test]
    fn induced_weight_contracts_to_ordered_claims() {
        let table = DomainTable::new(4, 6).unwrap();
        let level = level(2, 4, 6, Queries::Count(5));
        let positions = [0, 7, 23, 49, 63];
        let samples = [word(13), word(17)];
        let gamma = word(41);
        let message: Vec<_> = (0..16).map(|i| word(31 + i)).collect();
        let code = encode_by_definition(&message, 4, 6, 1).unwrap();
        let lambda = packed([5, 6]);
        for sample_count in 0..=samples.len() {
            for positions in [positions.as_slice(), &[]] {
                let sample_weights =
                    SampleWeight::batch(&samples[..sample_count], gamma, 4).unwrap();
                let mut coefficients = ClaimCoefficients::new(lambda);
                let mut expected = F128::zero();
                let mut scale = gamma;
                for &z in &samples[..sample_count] {
                    expected += scale * sample_value(z, &message).unwrap();
                    scale *= gamma;
                }
                for &position in positions {
                    expected += coefficients.next_query() * code[position];
                }
                let mut weight = vec![F128::zero(); 16];
                InductionPlan::new(
                    &table,
                    ClaimWeights {
                        samples: sample_weights,
                        lambda,
                        previous: &level,
                        positions,
                    },
                )
                .and_then(|plan| plan.add_to(&mut weight, &mut |_| {}))
                .unwrap();
                assert_eq!(inner_product(&message, &weight).unwrap(), expected);
            }
        }
    }

    // keep: (e) induced weights reject invalid geometry and positions before effects
    #[test]
    fn induced_weights_reject_geometry_before_observation_or_mutation() {
        let table = DomainTable::new(2, 3).unwrap();
        for (c, d, weight_len, sample_log, positions, part) in [
            (3, 4, 8, 3, &[0][..], WhirPart::Levels),
            (2, 4, 4, 2, &[0][..], WhirPart::Levels),
            (3, 2, 8, 3, &[0][..], WhirPart::Levels),
            (2, 3, 3, 2, &[0][..], WhirPart::FinalValues),
            (2, 3, 4, 3, &[0][..], WhirPart::FinalValues),
            (2, 3, 4, 2, &[8][..], WhirPart::Leaves),
            (2, 3, 4, 2, &[3, 3][..], WhirPart::Leaves),
            (2, 3, 4, 2, &[4, 1][..], WhirPart::Leaves),
        ] {
            let mut weight = vec![word(29); weight_len];
            let original = weight.clone();
            let mut events = Vec::new();
            let sample = SampleWeight::new(F128::one(), F128::one(), sample_log).unwrap();
            let result = InductionPlan::new(
                &table,
                ClaimWeights {
                    samples: vec![sample],
                    lambda: F128::one(),
                    previous: &level(1, c, d, Queries::All),
                    positions,
                },
            )
            .and_then(|plan| plan.add_to(&mut weight, &mut |event| events.push(event)));
            assert!(
                matches!(result, Err(WhirError::Shape { part: actual, .. }) if actual == part),
                "c={c} d={d} weight={weight_len} sample={sample_log} {positions:?}"
            );
            assert_eq!(weight, original);
            assert_eq!(events, [] as [Event; 0]);
        }
    }
}
