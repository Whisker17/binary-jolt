//! Positional challenge bytes and fixed-width rounds
//! (`docs/book/src/01-transcript.md`, "Positional messages").

use super::field::{OpeningElement, OpeningField};
use super::{
    error::{checked_product, try_vec, WhirError, WhirPart},
    params::{Level, Queries},
};
use crate::commitment::squeeze_bytes;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

/// Absorbs raw fixed fields, without a count or a byte-string wrapper.
pub fn append_elements<T: FieldTranscript<F128>>(
    transcript: &mut T,
    values: &[OpeningElement],
) -> Result<(), WhirError> {
    transcript.append_values(values);
    Ok(())
}

/// Successive powers `λ, λ², …` that batch one level's query claims, one per
/// distinct query in ascending position order. `ClaimBatch` batches the
/// univariate samples by an independent sequence of powers of `γ`; the
/// level-0 bridge combines its commit samples separately.
pub struct ClaimCoefficients<F: OpeningField = OpeningElement> {
    lambda: F,
    next: F,
}

impl<F: OpeningField> ClaimCoefficients<F> {
    /// The first claim has coefficient `λ`.
    pub fn new(lambda: F) -> Self {
        Self {
            lambda,
            next: lambda,
        }
    }

    /// Coefficient of the next distinct query, in ascending position order.
    pub fn next_query(&mut self) -> F {
        let coefficient = self.next;
        self.next *= self.lambda;
        coefficient
    }

    /// `Σ_i λ^(i+1)·t_i` over `terms` in the order of [`Self::next_query`], by
    /// Horner's rule: one product per claim.
    pub(crate) fn weighted_sum(lambda: F, terms: impl DoubleEndedIterator<Item = F>) -> F {
        let mut descending = terms.rev();
        let Some(leading) = descending.next() else {
            return F::zero();
        };
        descending.fold(leading, |sum, term| sum.horner_step(lambda, term)) * lambda
    }
}

/// Draws one element from exactly one 16-byte window; every window is canonical.
pub fn draw_element<T: FieldTranscript<F128>>(
    transcript: &mut T,
) -> Result<OpeningElement, WhirError> {
    Ok(transcript.challenge()?)
}

/// Draws coordinates in index order, keeping each element's draw boundary.
pub fn draw_point<T: FieldTranscript<F128>>(
    transcript: &mut T,
    len: usize,
) -> Result<Vec<OpeningElement>, WhirError> {
    let mut point = try_vec(WhirPart::Rounds, len)?;
    for _ in 0..len {
        point.push(draw_element(transcript)?);
    }
    Ok(point)
}

/// Draws positions with replacement in one byte call, then sorts and deduplicates.
/// An all-position level consumes no transcript bytes.
pub fn draw_positions<T: FieldTranscript<F128>>(
    transcript: &mut T,
    level: &Level,
) -> Result<Vec<usize>, WhirError> {
    let Queries::Count(count) = level.queries else {
        return project_positions(level, std::iter::empty());
    };
    let domain_len = query_domain_len(level.d)?;
    let count = usize::try_from(count).map_err(|_| WhirError::LengthOverflow {
        part: WhirPart::Leaves,
    })?;
    if count == 0 {
        return Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: 1,
            actual: 0,
        });
    }
    let byte_len = checked_product(WhirPart::Leaves, &[count, 4])?;
    let mut bytes = try_vec(WhirPart::Leaves, byte_len)?;
    let positions = try_vec(WhirPart::Leaves, count)?;
    bytes.resize(byte_len, 0);
    squeeze_bytes(transcript, &mut bytes)?;
    Ok(project_sampled_positions(
        domain_len,
        positions,
        query_words(&bytes),
    ))
}

/// Returns ascending, distinct positions from the low bits of each query word.
/// An exhaustive level enumerates its domain. A sampled level uses the supplied
/// words, whose count may come from a join schedule.
pub fn project_positions(
    level: &Level,
    words: impl ExactSizeIterator<Item = u32>,
) -> Result<Vec<usize>, WhirError> {
    let domain_len = query_domain_len(level.d)?;
    if level.queries == Queries::All {
        let mut positions = try_vec(WhirPart::Leaves, domain_len)?;
        positions.extend(0..domain_len);
        Ok(positions)
    } else {
        let positions = try_vec(WhirPart::Leaves, words.len())?;
        Ok(project_sampled_positions(domain_len, positions, words))
    }
}

fn query_domain_len(exponent: usize) -> Result<usize, WhirError> {
    let overflow = WhirError::LengthOverflow {
        part: WhirPart::Leaves,
    };
    if exponent > u32::BITS as usize {
        return Err(overflow);
    }
    1usize.checked_shl(exponent as u32).ok_or(overflow)
}

pub(super) fn query_words(bytes: &[u8]) -> impl ExactSizeIterator<Item = u32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
}

fn project_sampled_positions(
    domain_len: usize,
    mut positions: Vec<usize>,
    words: impl Iterator<Item = u32>,
) -> Vec<usize> {
    let mask = domain_len - 1;
    positions.extend(words.map(|word| word as usize & mask));
    positions.sort_unstable();
    positions.dedup();
    positions
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests assert successful challenge draws"
)]
mod tests {
    use super::{
        append_elements, draw_element, draw_point, draw_positions, project_positions,
        ClaimCoefficients,
    };
    use crate::whir::{
        error::{WhirError, WhirPart},
        field::OpeningElement,
        fold::RoundRecord,
        params::{Level, LevelKind, Queries},
    };
    use binary_jolt_transcript::LaneKeccak;
    use jolt_field::{CanonicalBytes, F128};
    use jolt_transcript::{Script, ScriptedTranscript};
    use std::collections::BTreeSet;

    use crate::transcript::BinaryJoltTranscript;
    type ByteTranscript = ScriptedTranscript<BinaryJoltTranscript, F128, Bytes>;
    #[derive(Default)]
    struct Bytes {
        draw: usize,
        fixtures: Vec<[u8; 16]>,
    }
    impl Script<F128> for Bytes {
        const UNPRICED: bool = false;
        fn draw(&mut self, values: &mut [F128]) {
            for value in values {
                let bytes = self
                    .fixtures
                    .get(self.draw)
                    .copied()
                    .unwrap_or_else(|| std::array::from_fn(|i| (16 * self.draw + i) as u8));
                *value = F128::from_raw(u128::from_le_bytes(bytes));
                self.draw += 1;
            }
        }
    }
    fn byte_transcript(fixtures: Vec<[u8; 16]>) -> ByteTranscript {
        ByteTranscript::scripted_by(
            jolt_transcript::prover_transcript::<LaneKeccak>(
                &jolt_transcript::protocol_tag(b"whir-helper-tests"),
                &0u64,
            ),
            Bytes { draw: 0, fixtures },
        )
    }

    // keep: (c) Claim combination matches its polynomial at the challenge
    #[test]
    fn claim_coefficients_are_successive_query_powers() {
        let lambda = OpeningElement::from_raw(2);
        let mut coefficients = ClaimCoefficients::new(lambda);
        let actual: Vec<_> = (0..5).map(|_| coefficients.next_query()).collect();
        let expected: Vec<_> = [2, 4, 8, 16, 32]
            .into_iter()
            .map(OpeningElement::from_raw)
            .collect();
        assert_eq!(actual, expected);
        // `X·1 + X²·(X + 1) + X³·(X² + 1)` is `0b10 ^ 0b1100 ^ 0b10_1000`.
        let terms = [1, 3, 5].map(OpeningElement::from_raw);
        assert_eq!(
            ClaimCoefficients::weighted_sum(lambda, terms.into_iter()),
            OpeningElement::from_raw(0b10_0110)
        );
        assert_eq!(
            ClaimCoefficients::weighted_sum(lambda, std::iter::empty()),
            OpeningElement::from_raw(0)
        );
    }

    // keep: (d) Element absorption preserves the transcript block boundary
    #[test]
    fn element_absorption_keeps_literal_single_body_across_stack_bound() {
        let element = OpeningElement::from_raw(1 | (2 << 64));
        let encoded = [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0];
        for count in [0, 1, 2, 4, 5, 33] {
            let mut transcript = byte_transcript(vec![]);
            append_elements(&mut transcript, &vec![element; count]).unwrap();
            let expected = encoded.repeat(count);
            if count == 0 {
                assert_eq!(transcript.absorbed(), [] as [&[u8]; 0]);
            } else {
                assert_eq!(transcript.absorbed(), vec![expected.as_slice()]);
            }
            assert_eq!(transcript.script().draw, 0);
        }
    }

    // keep: (d) Challenge draws preserve coordinate byte boundaries
    #[test]
    fn element_and_point_keep_literal_coordinate_boundaries() {
        let mut transcript = byte_transcript(vec![]);
        let point = draw_point(&mut transcript, 2).unwrap();
        for (coordinate, element) in point.iter().enumerate() {
            let mut bytes = [0; 16];
            element.to_bytes_le(&mut bytes);
            assert_eq!(bytes, std::array::from_fn(|i| (16 * coordinate + i) as u8));
        }
        assert_eq!(transcript.script().draw, 2);
        assert_eq!(transcript.absorbed(), [] as [&[u8]; 0]);
        let mut bytes = [0; 16];
        draw_element(&mut transcript)
            .unwrap()
            .to_bytes_le(&mut bytes);
        assert_eq!(bytes, std::array::from_fn(|i| (32 + i) as u8));
        assert_eq!(transcript.script().draw, 3);
    }

    // keep: (d) Sampled positions match literal challenge bytes
    #[test]
    fn positions_match_literal_d7_q5_bytes() {
        let mut transcript = byte_transcript(vec![
            [
                0xef, 0xbe, 0xad, 0xde, 0x67, 0x45, 0x23, 0x01, 0x81, 0x00, 0xff, 0xff, 0x67, 0x00,
                0x00, 0x80,
            ],
            [
                0x04, 0x03, 0x02, 0x01, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
                0xaa, 0xaa,
            ],
        ]);
        let level = Level {
            kind: LevelKind::Exact,
            grind_bits: None,
            fold_grind_bits: vec![],
            next_batch_grind_bits: None,
            k: 0,
            c: 6,
            d: 7,
            queries: Queries::Count(5),
            leaf_bytes: 16,
        };
        assert_eq!(
            draw_positions(&mut transcript, &level).unwrap(),
            [1, 4, 103, 111]
        );
        assert_eq!(transcript.script().draw, 2);
        assert_eq!(transcript.absorbed(), [] as [&[u8]; 0]);
        let mut next = [0; 16];
        draw_element(&mut transcript)
            .unwrap()
            .to_bytes_le(&mut next);
        assert_eq!(next.first(), Some(&32));
        assert_eq!(transcript.script().draw, 3);
    }

    // keep: (d) Exhaustive queries consume no transcript draws
    #[test]
    fn all_positions_draw_nothing_including_smallest_geometry() {
        let mut transcript = byte_transcript(vec![]);
        let level = Level {
            kind: LevelKind::Exact,
            grind_bits: None,
            fold_grind_bits: vec![],
            next_batch_grind_bits: None,
            k: 0,
            c: 2,
            d: 3,
            queries: Queries::All,
            leaf_bytes: 16,
        };
        assert_eq!(
            draw_positions(&mut transcript, &level).unwrap(),
            [0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(draw_point(&mut transcript, 0).unwrap(), [] as [F128; 0]);
        assert_eq!(transcript.script().draw, 0);
        assert_eq!(transcript.absorbed(), [] as [&[u8]; 0]);
    }

    // keep: (d) Round absorption uses a fixed width with zero tails
    #[test]
    fn whir_round_has_fixed_width_without_count_and_retains_zero_tails() {
        let mut transcript = byte_transcript(vec![]);
        RoundRecord::Scalar([F128::from_raw(7), F128::from_raw(0)]).append(&mut transcript);
        RoundRecord::Affine([1, 2, 0, 3].map(F128::from_raw)).append(&mut transcript);
        let words = |values: &[u128]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        assert_eq!(
            transcript.absorbed(),
            vec![words(&[7, 0]).as_slice(), words(&[1, 2, 0, 3]).as_slice(),]
        );
    }

    // keep: (e) Invalid challenge shapes fail before changing the transcript
    #[test]
    fn challenge_lengths_and_dimensions_fail_before_draws() {
        let mut transcript = byte_transcript(vec![]);
        assert_eq!(
            draw_point(&mut transcript, usize::MAX),
            Err(WhirError::LengthOverflow {
                part: WhirPart::Rounds
            })
        );
        for d in [33, usize::MAX] {
            let level = Level {
                kind: LevelKind::Exact,
                grind_bits: None,
                fold_grind_bits: vec![],
                next_batch_grind_bits: None,
                k: 0,
                c: 2,
                d,
                queries: Queries::Count(5),
                leaf_bytes: 16,
            };
            assert_eq!(
                draw_positions(&mut transcript, &level),
                Err(WhirError::LengthOverflow {
                    part: WhirPart::Leaves
                })
            );
        }
        let level = Level {
            kind: LevelKind::Exact,
            grind_bits: None,
            fold_grind_bits: vec![],
            next_batch_grind_bits: None,
            k: 0,
            c: 2,
            d: 3,
            queries: Queries::Count(0),
            leaf_bytes: 16,
        };
        assert_eq!(
            draw_positions(&mut transcript, &level),
            Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 1,
                actual: 0
            })
        );
        assert_eq!(transcript.script().draw, 0);
    }

    // keep: (c) Sampled query projection agrees with set reduction modulo the admitted domain.
    #[test]
    fn query_projection_checks_geometry_and_matches_the_position_set() {
        for d in (0..=64).chain([usize::MAX]) {
            let level = Level {
                kind: LevelKind::Exact,
                grind_bits: None,
                fold_grind_bits: vec![],
                next_batch_grind_bits: None,
                k: 0,
                c: 0,
                d,
                queries: Queries::Count(5),
                leaf_bytes: 16,
            };
            for count in [0, 1, 5, 256] {
                let words = (0..count).map(|word: u32| (word * 65_537).rotate_left(17));
                let actual = project_positions(&level, words.clone());
                if d <= u32::BITS as usize && d < usize::BITS as usize {
                    let modulus = 2u64.pow(d as u32);
                    let expected: BTreeSet<_> = words
                        .map(|word| (u64::from(word) % modulus) as usize)
                        .collect();
                    assert_eq!(actual.unwrap(), expected.into_iter().collect::<Vec<_>>());
                } else {
                    assert_eq!(
                        actual,
                        Err(WhirError::LengthOverflow {
                            part: WhirPart::Leaves
                        })
                    );
                }
            }
        }
    }
}
