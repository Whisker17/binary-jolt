//! Concrete reduction of the five committed functionals, `IncLink` when a family owns
//! `inc_link`, and the BitZ bridge's column reads, to one cycle point.

use crate::proof::DimensionedRelation;
use crate::stages::memory::read::verify::evaluate_with;
use std::sync::Arc;

use binary_jolt_arith::Layout;
use jolt_field::JoltField;
use jolt_protocol_traits::claims::SumcheckChallenges;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_transcript::FieldTranscript;
use jolt_verifier::stages::relations::{ConcreteSumcheck, ConcreteSumcheckChallenges};
use jolt_verifier::VerifierError;

use crate::claims::bits_reduction::BitsReductionSymbolic;
pub use crate::claims::bits_reduction::{
    BitsColumnClaim, BitsReductionChallenges, BitsReductionInputClaims, BitsReductionOutputClaims,
};
use crate::ids::{BitsReductionDerived, DerivedId, FamilyExpr, Router, FAMILY};
use crate::points::{self, PointsError};
use crate::public::routes::{
    factor_slots, word_slots, Factor, SHORT_VARIABLES, VARIANT_BITS_SOURCE,
};

/// Five committed functionals reduced over low-variable-first cycles to the layout-width transmitted bit columns.
/// Its input claims and fixed points come from batches `router.slots`, `router.cycles` and `memory.value`.
#[derive(Clone)]
pub struct BitsReduction<F: JoltField> {
    symbolic: BitsReductionSymbolic,
    output: FamilyExpr<F>,
    r_3: Arc<Vec<F>>,
    r_5: Arc<Vec<F>>,
    x: Vec<F>,
    weights: [Vec<(usize, F)>; 5],
    pos_zero: [F; 2],
    bridge: Vec<(usize, F)>,
    straddle: Vec<BitsColumnClaim<F>>,
}

impl<F: JoltField> BitsReduction<F> {
    /// Checks equal cycle widths and the short-slot point width, returning `PointsError` on mismatch.
    /// The points must be verified upstream outputs; checked inputs establish their common trace-width bound.
    pub fn new(layout: &Layout, r_3: Vec<F>, r_5: Vec<F>, x: Vec<F>) -> Result<Self, PointsError> {
        Self::new_shared(layout, Arc::new(r_3), Arc::new(r_5), x)
    }

    pub(crate) fn new_shared(
        layout: &Layout,
        r_3: Arc<Vec<F>>,
        r_5: Arc<Vec<F>>,
        x: Vec<F>,
    ) -> Result<Self, PointsError> {
        if r_5.len() != r_3.len() {
            return Err(PointsError::Dimension {
                expected: r_3.len(),
                actual: r_5.len(),
            });
        }
        if x.len() != SHORT_VARIABLES {
            return Err(PointsError::Dimension {
                expected: SHORT_VARIABLES,
                actual: x.len(),
            });
        }
        let bit = x.get(..6).ok_or(PointsError::Dimension {
            expected: 6,
            actual: x.len(),
        })?;
        let variant_words = word_slots(Router::Variant);
        let slot = x.get(variant_words.clone()).ok_or(PointsError::Dimension {
            expected: variant_words.end,
            actual: x.len(),
        })?;
        let x_low = points::eq_table(bit)?;
        let x_high = points::eq_table(slot)?;
        let split_weight = |low: &[F], high: &[F], index: usize| {
            let low_weight = low.get(index & 63).ok_or(PointsError::Index {
                index,
                variables: 10,
            })?;
            let high_weight = high.get(index >> 6).ok_or(PointsError::Index {
                index,
                variables: 10,
            })?;
            Ok::<F, PointsError>(*low_weight * *high_weight)
        };
        let mut weights: [Vec<(usize, F)>; 5] = std::array::from_fn(|_| Vec::new());
        for y in 0..64 {
            let weight = x_low.get(y).copied().ok_or(PointsError::Index {
                index: y,
                variables: 6,
            })?;
            if let Some(inc) = weights.get_mut(4) {
                inc.push((y, weight));
            }
        }
        // `Bits` column `y` is Variant source `512 + y` in every configuration:
        // `Inc` (columns 0–63) in word 8, then the read columns.
        for y in (0..64).chain(layout.variant_columns()) {
            if let Some(variant) = weights.get_mut(0) {
                variant.push((y, split_weight(&x_low, &x_high, VARIANT_BITS_SOURCE + y)?));
            }
        }
        let mut pos_zero = [F::zero(); 2];
        for ((descriptor, digit), index) in layout
            .pos_ra()
            .into_iter()
            .zip([Factor::Pos(0), Factor::Pos(1)])
            .zip(0..2)
        {
            let slots = factor_slots(Router::Shift, digit)?;
            let point = x.get(slots.clone()).ok_or(PointsError::Dimension {
                expected: slots.end,
                actual: x.len(),
            })?;
            let digit_weights = points::eq_table(point)?;
            let zero = digit_weights.first().copied().ok_or(PointsError::Index {
                index: 0,
                variables: 3,
            })?;
            if let Some(target) = pos_zero.get_mut(index) {
                *target = zero;
            }
            for digit in 1..=descriptor.indicators() {
                if let Some(target) = weights.get_mut(index + 1) {
                    target.push((
                        usize::from(descriptor.start()) + digit - 1,
                        digit_weights
                            .get(digit)
                            .copied()
                            .ok_or(PointsError::Index {
                                index: digit,
                                variables: 3,
                            })?
                            + zero,
                    ));
                }
            }
        }
        if let Some(branch) = weights.get_mut(3) {
            branch.push((layout.should_branch(), F::one()));
        }
        let symbolic = Self::symbolic_for(r_3.len(), layout);
        Ok(Self {
            output: symbolic.output_expression(),
            symbolic,
            r_3,
            r_5,
            x,
            weights,
            pos_zero,
            bridge: Vec::new(),
            straddle: Vec::new(),
        })
    }

    /// Adds `IncLink`, the direct link's `Inc(r_bit, r_3)`, as the sixth functional.
    #[must_use]
    pub fn with_inc_link(mut self) -> Self {
        self.symbolic.linked = true;
        self
    }

    /// Whether `IncLink` is reduced alongside the five fixed functionals.
    pub fn is_linked(&self) -> bool {
        self.symbolic.linked
    }

    /// Adds the BitZ bridge's reads as the last functional:
    /// `Σ_c w_c Bits[c](r_3)` over the sparse `support`, which the bridge's
    /// coefficients fixed after the reads were absorbed.
    #[must_use]
    pub fn with_bridge(mut self, support: Vec<(usize, F)>) -> Self {
        self.symbolic.bridged = true;
        self.bridge = support;
        self
    }

    pub(crate) fn with_straddle(mut self, columns: Vec<BitsColumnClaim<F>>) -> Self {
        self.symbolic.straddled = !columns.is_empty();
        self.straddle = columns;
        self
    }

    /// Whether the bridge's reads are reduced alongside the other functionals.
    pub fn is_bridged(&self) -> bool {
        self.symbolic.bridged
    }

    /// The bridge functional's sparse column support at `r_3`; empty without a bridge.
    pub fn bridge_support(&self) -> &[(usize, F)] {
        &self.bridge
    }

    /// Number of transmitted columns fixed by the layout.
    pub fn columns(&self) -> usize {
        self.symbolic.columns
    }

    /// The verified low-variable-first batch `router.cycles` cycle point used by the router functionals.
    pub fn r_3(&self) -> &[F] {
        &self.r_3
    }
    /// The verified low-variable-first batch `memory.value` cycle point used by the increment functional.
    pub fn r_5(&self) -> &[F] {
        &self.r_5
    }
    /// Sparse column supports in Variant, Pos0, Pos1, ShouldBranch and Inc order.
    /// `IncLink` shares the Inc support at `r_3`.
    pub fn weights(&self) -> &[Vec<(usize, F)>; 5] {
        &self.weights
    }
    /// The omitted-zero weights for the two position chunks at batch `router.slots`'s fixed short points.
    pub fn pos_zero(&self) -> [F; 2] {
        self.pos_zero
    }

    /// Consumed functional points with fixed column/bit/position coordinates before their upstream cycle coordinates.
    pub fn input_points(&self) -> BitsReductionInputClaims<Vec<F>> {
        BitsReductionInputClaims {
            variant_bits: self
                .x
                .iter()
                .take(10)
                .chain(self.r_3.iter())
                .copied()
                .collect(),
            pos_ra_0: self
                .x
                .iter()
                .skip(6)
                .take(3)
                .chain(self.r_3.iter())
                .copied()
                .collect(),
            pos_ra_1: self
                .x
                .iter()
                .skip(9)
                .take(3)
                .chain(self.r_3.iter())
                .copied()
                .collect(),
            should_branch: self.r_3.as_ref().clone(),
            inc: self
                .x
                .iter()
                .take(6)
                .chain(self.r_5.iter())
                .copied()
                .collect(),
            inc_link: self.is_linked().then(|| {
                self.x
                    .iter()
                    .take(6)
                    .chain(self.r_3.iter())
                    .copied()
                    .collect()
            }),
            bridge: self.is_bridged().then(|| self.r_3.as_ref().clone()),
        }
    }

    /// The terminal coefficient of one transmitted column at the low-variable-first cycle point.
    /// Returns `PointsError` for a column outside `0..Layout::columns()` or a mismatched cycle width.
    pub fn column_weight(
        &self,
        column: usize,
        point: &[F],
        challenges: &BitsReductionChallenges<F>,
    ) -> Result<F, PointsError> {
        if column >= self.columns() {
            return Err(PointsError::MissingColumn { column });
        }
        self.column_weights(point, challenges)?
            .get(column)
            .copied()
            .ok_or(PointsError::MissingColumn { column })
    }

    /// The terminal coefficients of all transmitted columns at a low-variable-first cycle point.
    /// Returns `PointsError` unless its width matches the verified upstream cycle points.
    pub fn column_weights(
        &self,
        point: &[F],
        challenges: &BitsReductionChallenges<F>,
    ) -> Result<Vec<F>, PointsError> {
        let cycle_3 = points::eq(&self.r_3, point)?;
        let cycle_5 = points::eq(&self.r_5, point)?;
        let coefficients = [
            cycle_3 * challenges.variant_bits,
            cycle_3 * challenges.pos_ra_0,
            cycle_3 * challenges.pos_ra_1,
            cycle_3 * challenges.should_branch,
            cycle_5 * challenges.inc
                + challenges
                    .inc_link
                    .map_or_else(F::zero, |inc_link| cycle_3 * inc_link),
        ];
        let bridge = challenges
            .bridge
            .map_or_else(F::zero, |bridge| cycle_3 * bridge);
        let mut columns = vec![F::zero(); self.columns()];
        let supports = self
            .weights
            .iter()
            .zip(coefficients)
            .chain([(&self.bridge, bridge)])
            .chain(
                challenges
                    .straddle
                    .iter()
                    .map(|claim| (&claim.support, cycle_3)),
            );
        for (weights, coefficient) in supports {
            for &(column, weight) in weights {
                *columns
                    .get_mut(column)
                    .ok_or(PointsError::MissingColumn { column })? += coefficient * weight;
            }
        }
        Ok(columns)
    }

    fn term_error(error: PointsError) -> VerifierError {
        VerifierError::StageClaimSumcheckFailed {
            stage: "BitsReduction".to_owned(),
            reason: error.to_string(),
        }
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for BitsReduction<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    type Symbolic = BitsReductionSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    /// Five scalars in field order, then `c.IncLink` only when linked, then
    /// `c.Bridge` when bridged and the straddle coefficients for Zicclsm.
    fn draw_challenges<T: FieldTranscript<F>>(
        &self,
        transcript: &mut T,
    ) -> Result<ConcreteSumcheckChallenges<F, Self>, VerifierError> {
        let count = if self.is_linked() { 6 } else { 5 };
        let mut draw = || {
            transcript
                .challenge()
                .map_err(|_| VerifierError::TranscriptRejected)
        };
        let values = (0..count).map(|_| draw()).collect::<Result<Vec<F>, _>>()?;
        let mut challenges = BitsReductionChallenges::from_transcript_values(values.into_iter())
            .map_err(VerifierError::from)?;
        challenges.bridge = self.is_bridged().then(&mut draw).transpose()?;
        if self.symbolic.straddled {
            let coefficients = transcript
                .challenge_vector(self.straddle.len())
                .map_err(|_| VerifierError::TranscriptRejected)?;
            let mut claim = BitsColumnClaim {
                support: Vec::new(),
                value: F::zero(),
            };
            for (column, coefficient) in self.straddle.iter().zip(coefficients) {
                claim.support.extend(
                    column
                        .support
                        .iter()
                        .map(|&(index, weight)| (index, coefficient * weight)),
                );
                claim.value += coefficient * column.value;
            }
            challenges.straddle = Some(claim);
        }
        Ok(challenges)
    }
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn cached_output_expression(&self) -> Option<&FamilyExpr<F>> {
        Some(&self.output)
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn expected_output(
        &self,
        _inputs: &BitsReductionInputClaims<Vec<F>>,
        values: &BitsReductionOutputClaims<F>,
        outputs: &BitsReductionOutputClaims<Vec<F>>,
        challenges: &BitsReductionChallenges<F>,
    ) -> Result<F, VerifierError> {
        let point = outputs
            .columns
            .first()
            .ok_or_else(|| Self::term_error(PointsError::MissingColumn { column: 0 }))?;
        let weights = self
            .column_weights(point, challenges)
            .map_err(Self::term_error)?;
        evaluate_with(&self.output, values, challenges, |id| match id {
            DerivedId::BitsReduction(BitsReductionDerived::ColumnWeight(column)) => weights
                .get(*column)
                .copied()
                .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        })
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &BitsReductionInputClaims<Vec<F>>,
    ) -> Result<BitsReductionOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(Self::term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(BitsReductionOutputClaims {
            columns: vec![point.to_vec()],
        })
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_input_term(
        &self,
        id: &DerivedId,
        challenges: &BitsReductionChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::BitsReduction(BitsReductionDerived::PosZero(digit)) => self
                .pos_zero
                .get(*digit)
                .copied()
                .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
            DerivedId::BitsReduction(BitsReductionDerived::StraddleColumns) => challenges
                .straddle
                .as_ref()
                .map(|claim| claim.value)
                .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &BitsReductionInputClaims<Vec<F>>,
        outputs: &BitsReductionOutputClaims<Vec<F>>,
        challenges: &BitsReductionChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::BitsReduction(BitsReductionDerived::ColumnWeight(column)) => {
                let point = outputs
                    .columns
                    .first()
                    .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })?;
                self.column_weight(*column, point, challenges)
                    .map_err(Self::term_error)
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
}

impl<F: JoltField> DimensionedRelation<F> for BitsReduction<F> {
    type Dimensions = (usize, usize);

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        BitsReductionSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, layout: &Layout) -> Self::Dimensions {
        (log_T, layout.columns())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests inspect valid constructed relations"
)]
mod tests {
    use super::*;
    use crate::public::routes::{source_list, RouteTensors, SourceWord, ROUTERS};
    use crate::transcript::recorded_fixture;
    use jolt_field::{One, Zero, F128};

    // keep: (d) the straddle coefficients follow the native, increment and bridge draws
    #[test]
    fn straddle_coefficients_follow_the_existing_bits_draws() {
        let layout = Layout::new(20, 20, 0).unwrap();
        let one = F128::one();
        let claims = (0..1)
            .map(|column| BitsColumnClaim {
                support: vec![(column, one)],
                value: F128::zero(),
            })
            .collect();
        let reduction = BitsReduction::new(&layout, vec![one; 2], vec![one; 2], vec![one; 17])
            .unwrap()
            .with_inc_link()
            .with_bridge(vec![(0, one)])
            .with_straddle(claims);
        let mut transcript = recorded_fixture(b"straddle-bits");
        let mut expected = recorded_fixture(b"straddle-bits");
        let draws = reduction.draw_challenges(&mut transcript).unwrap();
        for _ in 0..7 {
            let _ = expected.challenge().unwrap();
        }
        let expected: Vec<_> = expected
            .challenge_vector(1)
            .unwrap()
            .into_iter()
            .enumerate()
            .collect();
        assert_eq!(draws.straddle.unwrap().support, expected);
    }

    // keep: (c) reduction and routing read only occupied witness columns
    #[test]
    fn unread_regions_have_no_relation_support() {
        for (b, a) in [(20, 20), (24, 24)] {
            let layout = Layout::new(b, a, 0).unwrap();
            let occupied = |y| y < 66 || layout.direct_columns().contains(&y);
            let reduction = BitsReduction::new(
                &layout,
                vec![F128::one(); 2],
                vec![F128::one(); 2],
                vec![F128::one(); 17],
            )
            .unwrap();
            for weights in reduction.weights() {
                for &(column, _) in weights {
                    assert!(
                        occupied(column),
                        "BitsReduction reads column {column} at ({b}, {a})"
                    );
                }
            }
            let routes = RouteTensors::lane(&layout, false).unwrap();
            for router in ROUTERS {
                let list = source_list(router, &layout, false);
                for entry in routes.entries(router).unwrap() {
                    let word = list.words.get(entry.source / 64);
                    if word == Some(&SourceWord::Inc) {
                        assert!(occupied(entry.source % 64));
                    } else if let Some(range) = &list.committed {
                        let column = entry.source.wrapping_sub(VARIANT_BITS_SOURCE);
                        if range.contains(&column) {
                            assert!(
                                occupied(column),
                                "router reads column {column} at ({b}, {a})"
                            );
                        }
                    }
                }
            }
            if b == 24 {
                assert!((246..256).all(|y| !occupied(y)));
            }
        }
    }
}
