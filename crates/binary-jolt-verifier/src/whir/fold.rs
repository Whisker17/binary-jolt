//! The lane fold of `docs/book/src/02-commitment.md`: the round record,
//! the claim update and the leaf fold, shared by the prover and the verifier.

use super::error::{try_vec, WhirError, WhirPart};
use super::field::{pack, OpeningElement, OpeningField};
use super::merkle::LeafView;
use super::projection::OverflowScratch;
use binary_jolt_transcript::sumcheck::append_scheduled_round;
use jolt_field::{Field, One, Zero, F128};
use jolt_transcript::FieldTranscript;

/// Whether a round sends `u_0, u_2` alone or also `e_0, e_1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldForm {
    Scalar,
    Affine,
}

impl FoldForm {
    /// Fields in one round record, fixed by its public form.
    pub const fn slots(self) -> usize {
        match self {
            Self::Scalar => 2,
            Self::Affine => 4,
        }
    }
}

/// One fold round's record: `u_0, u_2`, then `e_0, e_1` for an affine round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundRecord<F = OpeningElement> {
    Scalar([F; 2]),
    Affine([F; 4]),
}

impl<F: OpeningField> RoundRecord<F> {
    pub const fn form(&self) -> FoldForm {
        match self {
            Self::Scalar(_) => FoldForm::Scalar,
            Self::Affine(_) => FoldForm::Affine,
        }
    }

    /// The record's fields in wire and transcript order.
    pub fn values(&self) -> &[F] {
        match self {
            Self::Scalar(values) => values,
            Self::Affine(values) => values,
        }
    }
}

impl RoundRecord {
    /// Absorbs the record's fixed-width fields without a count word.
    pub fn append<T: FieldTranscript<F128>>(&self, transcript: &mut T) {
        append_scheduled_round(transcript, self.values());
    }
}

/// The verifier's challenges for one fold round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldChallenges<F = OpeningElement> {
    Scalar { a: F },
    Affine { a: F, b: F },
}

impl<F: OpeningField> FoldChallenges<F> {
    pub const fn form(&self) -> FoldForm {
        match self {
            Self::Scalar { .. } => FoldForm::Scalar,
            Self::Affine { .. } => FoldForm::Affine,
        }
    }

    /// The coordinate of the final sumcheck point; `b` never enters it.
    pub const fn a(&self) -> F {
        match *self {
            Self::Scalar { a } | Self::Affine { a, .. } => a,
        }
    }

    /// The claim after the round,
    /// `σ' = u_0 + (σ + u_2)·a + u_2·a² + b·((1 + a)·e_0 + a·e_1)`.
    /// A record of the other form is a shape error.
    pub fn next_claim(&self, sigma: F, record: &RoundRecord<F>) -> Result<F, WhirError> {
        let scalar = |a, u_0, u_2: F| u_2.horner_step(a, sigma + u_2).horner_step(a, u_0);
        match (*self, *record) {
            (Self::Scalar { a }, RoundRecord::Scalar([u_0, u_2])) => Ok(scalar(a, u_0, u_2)),
            (Self::Affine { a, b }, RoundRecord::Affine([u_0, u_2, e_0, e_1])) => {
                let correction = e_0.add_product(a, e_0 + e_1);
                Ok(scalar(a, u_0, u_2).add_product(b, correction))
            }
            _ => Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: self.form().slots(),
                actual: record.form().slots(),
            }),
        }
    }
}

fn check_fold_width(rounds: usize, actual: usize) -> Result<(), WhirError> {
    let expected = u32::try_from(rounds)
        .ok()
        .and_then(|k| 1usize.checked_shl(k))
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::LaneValues,
        })?;
    if actual != expected {
        return Err(WhirError::Shape {
            part: WhirPart::LaneValues,
            expected,
            actual,
        });
    }
    Ok(())
}

#[inline]
fn fold_pair<F: OpeningField>(even: F, odd: F, a: F) -> F {
    even.add_product(a, even + odd)
}

/// Folds one leaf's lanes through its level's rounds, low lane bit first, at
/// the position's field point `β(x)`, and returns the folded value. The lane
/// count must be `2^rounds.len()`; the lanes are overwritten.
pub fn fold_leaf<F: OpeningField>(
    lanes: &mut [F],
    rounds: &[FoldChallenges<F>],
    beta_x: F,
) -> Result<F, WhirError> {
    check_fold_width(rounds.len(), lanes.len())?;
    Ok(fold_in_place(lanes, rounds, beta_x))
}

#[expect(
    clippy::indexing_slicing,
    reason = "checked power-of-two length is nonzero and each pair precedes the next output"
)]
fn fold_in_place<F: OpeningField>(lanes: &mut [F], rounds: &[FoldChallenges<F>], beta_x: F) -> F {
    let mut len = lanes.len();
    for &round in rounds {
        len /= 2;
        match round {
            FoldChallenges::Scalar { a } => F::fold_adjacent(&mut lanes[..2 * len], a),
            FoldChallenges::Affine { a, b } => {
                let right = a.add_product(b, beta_x);
                let left = F::one() + a;
                for i in 0..len {
                    lanes[i] = (lanes[2 * i] * left).add_product(lanes[2 * i + 1], right);
                }
            }
        }
    }
    lanes[0]
}

const MAX_NORMALIZED_ROUNDS: usize = 8;

// Factor all left coefficients out of the tree with one batch inversion.
// A zero factor needs the original two-coefficient fold.
fn normalize(
    rounds: &[FoldChallenges],
    ratios: &mut [OpeningElement],
    slopes: &mut [OpeningElement],
) -> Option<OpeningElement> {
    if rounds.is_empty() || rounds.len() > ratios.len() {
        return None;
    }
    let mut scale = OpeningElement::one();
    for (prefix, round) in ratios.iter_mut().zip(rounds) {
        *prefix = scale;
        scale *= OpeningElement::one() + round.a();
    }
    let mut inverse = scale.inverse()?;
    for ((ratio, slope), round) in ratios.iter_mut().zip(slopes).zip(rounds).rev() {
        let reciprocal = *ratio * inverse;
        *ratio = round.a() * reciprocal;
        if let FoldChallenges::Affine { b, .. } = round {
            *slope = *b * reciprocal;
        }
        inverse *= OpeningElement::one() + round.a();
    }
    Some(scale)
}

#[inline(always)]
fn fold4_raw(words: &[u64; 8], r0: OpeningElement, r1: OpeningElement) -> OpeningElement {
    let v0 = pack(words[0], words[1]).add_product(r0, pack(words[2], words[3]));
    let v1 = pack(words[4], words[5]).add_product(r0, pack(words[6], words[7]));
    v0.add_product(r1, v1)
}

#[inline(always)]
fn fold8_raw(
    words: &[u64; 16],
    r0: OpeningElement,
    r1: OpeningElement,
    r2: OpeningElement,
) -> OpeningElement {
    let lo = pack(words[0], words[1])
        .add_product(r0, pack(words[2], words[3]))
        .add_product(
            r1,
            pack(words[4], words[5]).add_product(r0, pack(words[6], words[7])),
        );
    let hi = pack(words[8], words[9])
        .add_product(r0, pack(words[10], words[11]))
        .add_product(
            r1,
            pack(words[12], words[13]).add_product(r0, pack(words[14], words[15])),
        );
    lo.add_product(r2, hi)
}

#[expect(
    clippy::indexing_slicing,
    reason = "rounds.len() <= MAX_NORMALIZED_ROUNDS and leaf.len() == 2 << rounds.len()"
)]
#[inline]
fn fold_leaf_ratios(
    leaf: &[u64],
    ratios: &[OpeningElement],
    lanes: &mut [OpeningElement],
) -> OpeningElement {
    match ratios {
        &[r0] => pack(leaf[0], leaf[1]).add_product(r0, pack(leaf[2], leaf[3])),
        &[r0, r1] => {
            let chunk: &[u64; 8] = &leaf.as_chunks::<8>().0[0];
            fold4_raw(chunk, r0, r1)
        }
        &[r0, r1, r2] => {
            let chunk: &[u64; 16] = &leaf.as_chunks::<16>().0[0];
            fold8_raw(chunk, r0, r1, r2)
        }
        &[r0, r1, r2, r3] => {
            let chunks = leaf.as_chunks::<16>().0;
            let a = fold8_raw(&chunks[0], r0, r1, r2);
            let b = fold8_raw(&chunks[1], r0, r1, r2);
            a.add_product(r3, b)
        }
        &[r0, r1, r2, r3, r4] => {
            let chunks = leaf.as_chunks::<16>().0;
            let a = fold8_raw(&chunks[0], r0, r1, r2);
            let b = fold8_raw(&chunks[1], r0, r1, r2);
            let c = fold8_raw(&chunks[2], r0, r1, r2);
            let d = fold8_raw(&chunks[3], r0, r1, r2);
            a.add_product(r3, b).add_product(r4, c.add_product(r3, d))
        }
        &[r0, r1, r2, ref rest @ ..] => {
            let chunks = leaf.as_chunks::<16>().0;
            let mut len = chunks.len();
            for (out, chunk) in lanes[..len].iter_mut().zip(chunks) {
                *out = fold8_raw(chunk, r0, r1, r2);
            }
            for &ratio in rest {
                len /= 2;
                for i in 0..len {
                    lanes[i] = lanes[2 * i].add_product(ratio, lanes[2 * i + 1]);
                }
            }
            lanes[0]
        }
        [] => pack(leaf[0], leaf[1]),
    }
}

#[derive(Default)]
pub(super) struct LeafFold {
    lanes: Vec<OpeningElement>,
    overflow: OverflowScratch,
}

impl LeafFold {
    /// Each opened leaf folded through its level's rounds at its position, plus
    /// the overflow correction `H_i(β(x))` of a Johnson level: the query
    /// claim `c_x` on the next message.
    #[expect(
        clippy::indexing_slicing,
        reason = "rounds.len() <= MAX_NORMALIZED_ROUNDS bounds fixed ratio buffers"
    )]
    pub(super) fn folded_leaf_view(
        &mut self,
        rounds: &[FoldChallenges],
        positions: &[usize],
        leaves: LeafView<'_>,
        c: usize,
        overflow: &[OpeningElement],
    ) -> Result<Vec<OpeningElement>, WhirError> {
        if leaves.count != positions.len() {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: positions.len(),
                actual: leaves.count,
            });
        }
        let mut values = try_vec(WhirPart::Leaves, leaves.count)?;
        if leaves.count == 0 {
            return Ok(values);
        }
        let width = leaves.width / 2;
        check_fold_width(rounds.len(), width)?;
        let overflow_prefix = OverflowScratch::prepare_prefix(c, overflow.len())?;
        let mut offsets = [OpeningElement::zero(); MAX_NORMALIZED_ROUNDS];
        let mut slopes = [OpeningElement::zero(); MAX_NORMALIZED_ROUNDS];
        let scale = normalize(rounds, &mut offsets, &mut slopes);
        let needed_lanes = if scale.is_some() && rounds.len() <= 5 {
            0
        } else if scale.is_some() {
            width >> 3
        } else {
            width / 2
        };
        if needed_lanes > self.lanes.len() {
            self.lanes
                .try_reserve_exact(needed_lanes - self.lanes.len())
                .map_err(|_| WhirError::Allocation {
                    part: WhirPart::LaneValues,
                })?;
            self.lanes.resize(needed_lanes, OpeningElement::zero());
        }
        let lanes = &mut self.lanes[..needed_lanes];
        let mut ratios = offsets;
        let has_affine = rounds
            .iter()
            .any(|r| matches!(r, FoldChallenges::Affine { .. }));
        for (leaf, &x) in leaves.iter().zip(positions) {
            let value = if let Some(scale) = scale {
                let ratios = &mut ratios[..rounds.len()];
                if has_affine {
                    let beta = position_point(x);
                    for (i, ratio) in ratios.iter_mut().enumerate() {
                        *ratio = offsets[i].add_product(slopes[i], beta);
                    }
                }
                fold_leaf_ratios(leaf, ratios, lanes) * scale
            } else if let Some((&first, remaining)) = rounds.split_first() {
                let beta_x = position_point(x);
                let pairs = leaf
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&[lo_e, hi_e, lo_o, hi_o]| (pack(lo_e, hi_e), pack(lo_o, hi_o)));
                match first {
                    FoldChallenges::Scalar { a } => {
                        for (out, (even, odd)) in lanes.iter_mut().zip(pairs) {
                            *out = fold_pair(even, odd, a);
                        }
                    }
                    FoldChallenges::Affine { a, b } => {
                        let right = a.add_product(b, beta_x);
                        let left = OpeningElement::one() + a;
                        for (out, (even, odd)) in lanes.iter_mut().zip(pairs) {
                            *out = (even * left).add_product(odd, right);
                        }
                    }
                }
                fold_in_place(lanes, remaining, beta_x)
            } else {
                let ([low, high], _) = leaf.split_first_chunk::<2>().ok_or(WhirError::Shape {
                    part: WhirPart::LaneValues,
                    expected: 1,
                    actual: 0,
                })?;
                pack(*low, *high)
            };
            values.push(if overflow.is_empty() {
                value
            } else {
                value
                    + self
                        .overflow
                        .evaluate_prepared(c, overflow, overflow_prefix, x)
            });
        }
        Ok(values)
    }
}

/// The field point `β(x)` of position `x` in every level's domain.
pub fn position_point<F: OpeningField>(x: usize) -> F {
    F::from_raw_bits(x as u128)
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests fold fixed-length vectors"
)]
mod tests {
    use super::{fold_leaf, FoldChallenges, FoldForm, LeafFold, LeafView, RoundRecord};
    use crate::whir::error::{WhirError, WhirPart};
    use jolt_field::{One, Zero, F128};

    fn elements(seed: u128, len: usize) -> Vec<F128> {
        (0..len as u128)
            .map(|i| F128::from_raw((seed + i).rotate_left(77) ^ ((3 * i + 5) * 0x9e37_79b9)))
            .collect()
    }

    fn inner(m: &[F128], w: &[F128]) -> F128 {
        m.iter().zip(w).map(|(m, w)| *m * *w).sum()
    }

    /// `(1+a)·x_e + a·x_o` over adjacent pairs: the multilinear fold.
    fn fold(values: &[F128], a: F128) -> Vec<F128> {
        values
            .chunks(2)
            .map(|pair| (F128::one() + a) * pair[0] + a * pair[1])
            .collect()
    }

    #[test]
    fn claim_update_tracks_the_folded_inner_product() {
        // With m' = (1+a)m_e + a·m_o + b·n and ω' the multilinear
        // fold, σ' = Σ m'·ω' when e_0 = ⟨n, ω_e⟩ and e_1 = ⟨n, ω_o⟩. The
        // identity holds for every vector n, so an arbitrary one stands for
        // N(m_o). The scalar round is the case b = 0.
        let (m, w, n) = (elements(1, 16), elements(2, 16), elements(3, 8));
        let [a, b] = <[F128; 2]>::try_from(elements(4, 2)).unwrap();
        let pairs =
            |v: &[F128]| -> (Vec<F128>, Vec<F128>) { v.chunks(2).map(|p| (p[0], p[1])).unzip() };
        let ((m_e, m_o), (w_e, w_o)) = (pairs(&m), pairs(&w));
        let sum = |x: &[F128], y: &[F128]| -> Vec<F128> {
            x.iter().zip(y).map(|(x, y)| *x + *y).collect()
        };
        // h(Z) = Σ (m_e + Z(m_e + m_o))·(ω_e + Z(ω_e + ω_o)).
        let u_0 = inner(&m_e, &w_e);
        let u_2 = inner(&sum(&m_e, &m_o), &sum(&w_e, &w_o));
        let sigma = inner(&m, &w);
        let affine = RoundRecord::Affine([u_0, u_2, inner(&n, &w_e), inner(&n, &w_o)]);
        let next: Vec<F128> = fold(&m, a)
            .iter()
            .zip(&n)
            .map(|(f, n)| *f + b * *n)
            .collect();
        assert_eq!(
            FoldChallenges::Affine { a, b }
                .next_claim(sigma, &affine)
                .unwrap(),
            inner(&next, &fold(&w, a))
        );
        let scalar = FoldChallenges::Scalar { a };
        assert_eq!(
            scalar
                .next_claim(sigma, &RoundRecord::Scalar([u_0, u_2]))
                .unwrap(),
            inner(&fold(&m, a), &fold(&w, a))
        );
        assert_eq!(
            scalar.next_claim(sigma, &affine),
            Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: FoldForm::Scalar.slots(),
                actual: FoldForm::Affine.slots(),
            })
        );
    }

    #[test]
    fn leaf_fold_evaluates_the_affine_fold_at_the_position() {
        // v' = (1+a)·v_e + a·v_o + b·β(x)·v_o, round by round.
        let lanes = elements(5, 8);
        let [beta_x, a_0, b_0, a_1, a_2, b_2] = <[F128; 6]>::try_from(elements(6, 6)).unwrap();
        let rounds = [
            FoldChallenges::Affine { a: a_0, b: b_0 },
            FoldChallenges::Scalar { a: a_1 },
            FoldChallenges::Affine { a: a_2, b: b_2 },
        ];
        let mut expected = lanes.clone();
        for (a, t) in [
            (a_0, b_0 * beta_x),
            (a_1, F128::zero()),
            (a_2, b_2 * beta_x),
        ] {
            expected = expected
                .chunks(2)
                .map(|p| (F128::one() + a) * p[0] + a * p[1] + t * p[1])
                .collect();
        }
        assert_eq!(
            fold_leaf(&mut lanes.clone(), &rounds, beta_x).unwrap(),
            expected[0]
        );
        assert_eq!(
            fold_leaf(&mut lanes.clone(), &rounds[..2], beta_x),
            Err(WhirError::Shape {
                part: WhirPart::LaneValues,
                expected: 4,
                actual: 8,
            })
        );
    }

    // keep: (c) packed leaf folds agree with the scalar definition even at zero left coefficients
    #[test]
    fn packed_leaf_folds_match_with_reused_scratch() {
        let mut scratch = LeafFold::default();
        for k in (0..=9).rev() {
            let lanes = elements(7, 1 << k);
            let words: Vec<_> = lanes
                .iter()
                .flat_map(|v| [v.to_raw() as u64, (v.to_raw() >> 64) as u64])
                .collect();
            let view = LeafView::new(&words, words.len(), 1).unwrap();
            for first in [F128::one(), F128::from_raw(5)] {
                let rounds: Vec<_> = (0..k)
                    .map(|i| {
                        if i % 2 == 0 {
                            FoldChallenges::Affine {
                                a: first,
                                b: F128::from_raw(17),
                            }
                        } else {
                            FoldChallenges::Scalar {
                                a: F128::from_raw(9),
                            }
                        }
                    })
                    .collect();
                let expected = fold_leaf(&mut lanes.clone(), &rounds, F128::from_raw(11)).unwrap();
                assert_eq!(
                    scratch
                        .folded_leaf_view(&rounds, &[11], view, 0, &[])
                        .unwrap(),
                    [expected]
                );
            }
        }
    }
}
