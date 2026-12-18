//! Concrete address phase of public bytecode read checking.

use crate::proof::DimensionedRelation;
use binary_jolt_arith::{Bytecode, Configuration, Grid, Layout, SHEET_COLUMNS};
use jolt_field::JoltField;
use jolt_protocol_traits::claims::SumcheckChallenges;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_transcript::FieldTranscript;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;

use super::verify::term_error;
use crate::claims::bytecode_read::{
    BytecodeConsumer, BytecodeReadAddressSymbolic, FamilyOccupancy,
};
pub use crate::claims::bytecode_read::{
    BytecodeReadAddressChallenges, BytecodeReadAddressInputClaims, BytecodeReadAddressOutputClaims,
};
use crate::error::BinaryJoltVerifierError;
use crate::ids::{
    BytecodeAddressDerived, BytecodeChallenge, ChallengeId, DerivedId, OpeningId, FAMILY,
};
use crate::points::{self, PointsError, WordLift};
pub use crate::public::bytecode::BytecodeReadPoints;
use crate::public::bytecode::{BytecodeWeights, HaltSuccessor};
use crate::statement::check_final_pc;
use std::{collections::BTreeSet, sync::Arc};

/// Address relation over a low-variable-first bytecode index, using earlier router and state points.
#[derive(Clone)]
pub struct BytecodeReadAddress<F: JoltField> {
    symbolic: BytecodeReadAddressSymbolic,
    configuration: Configuration,
    extent: u64,
    points: BytecodeReadPoints<F>,
    lift: Arc<WordLift<F>>,
    entry_pc: F,
    final_pc: F,
    final_index: Option<usize>,
    straddle: Option<F>,
}

impl<F: JoltField> BytecodeReadAddress<F> {
    /// Constructs an address relation with the public program and an aligned,
    /// in-range final PC. Membership in a valid row is proved by the sumcheck.
    pub fn new(
        pc_base: u64,
        log_K_bytecode: usize,
        points: BytecodeReadPoints<F>,
        entry_pc: u64,
        final_pc: u64,
        configuration: Configuration,
        extent: u64,
    ) -> Result<Self, BinaryJoltVerifierError> {
        Bytecode::check_aperture(pc_base, extent, log_K_bytecode, configuration)
            .map_err(PointsError::from)
            .map_err(term_error)?;
        let grid = Grid::for_configuration(pc_base, extent, configuration);
        let index = check_final_pc(&grid, log_K_bytecode, final_pc)?;
        let mut relation =
            Self::for_geometry(log_K_bytecode, points, configuration).map_err(term_error)?;
        relation.extent = extent;
        relation.entry_pc = relation.lift.evaluate(entry_pc);
        relation.final_pc = relation
            .points
            .r_3
            .iter()
            .fold(relation.lift.evaluate(final_pc), |value, coordinate| {
                value * *coordinate
            });
        relation.final_index = Some(index);
        Ok(relation)
    }

    fn eq_final(&self, point: &[F]) -> Result<F, VerifierError> {
        points::eq_index(point, self.final_index()?).map_err(term_error)
    }

    fn halt_coefficient(code: u8) -> F {
        F::from_bytes_le_reduced(&HaltSuccessor::coefficient(code).to_le_bytes())
    }

    /// Keeps endpoint membership at the real text successor while correcting
    /// the public Next term at the last real row of a padded chunk.
    pub(super) fn with_cut(
        mut self,
        final_pc: u64,
        t_c: u64,
        pc_out: u64,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let last = 1_u64 << self.points.r_3.len();
        if t_c == 0 || t_c >= last {
            return Err(BinaryJoltVerifierError::ContinuationStatement { check: 2 });
        }
        let endpoint = self.lift.evaluate(final_pc);
        self.final_pc = self.points.r_3.iter().fold(endpoint, |v, q| v * *q)
            + points::eq_index(&self.points.r_3, (t_c - 1) as usize).map_err(term_error)?
                * (self.lift.evaluate(pc_out) + endpoint);
        Ok(self)
    }

    /// Admits the native and family consumer inventories. An empty
    /// family's lane claim is zero, and an absent memory family contributes no tag.
    pub(super) fn for_geometry(
        log_K_bytecode: usize,
        points: BytecodeReadPoints<F>,
        configuration: Configuration,
    ) -> Result<Self, PointsError> {
        if !(1..=configuration.max_log_bytecode()).contains(&log_K_bytecode) {
            return Err(PointsError::Dimension {
                expected: configuration.max_log_bytecode(),
                actual: log_K_bytecode,
            });
        }
        points.validate_for(configuration)?;
        let lift = Arc::new(WordLift::new(&points.r_bit)?);
        Ok(Self {
            symbolic: Self::symbolic_with((log_K_bytecode, configuration)),
            configuration,
            extent: 0,
            points,
            lift,
            entry_pc: F::zero(),
            final_pc: F::zero(),
            final_index: None,
            straddle: None,
        })
    }

    /// Aligned, in-range final index; membership is proved by the sumcheck and static opening.
    pub fn final_index(&self) -> Result<usize, VerifierError> {
        self.final_index
            .ok_or(VerifierError::StageClaimSumcheckFailed {
                stage: "BytecodeReadAddress".to_owned(),
                reason: "dimension-only relation has no final PC".to_owned(),
            })
    }

    /// Connects the advice consumer to its producer when an advice family is occupied.
    #[must_use]
    pub fn with_occupancy(mut self, occupancy: FamilyOccupancy) -> Self {
        self.symbolic.occupancy = occupancy;
        self
    }

    pub(crate) fn with_straddle(mut self, claim: F) -> Self {
        self.symbolic.straddle = true;
        self.straddle = Some(claim);
        self
    }

    pub(crate) fn with_halt_check(mut self, panic: bool) -> Self {
        self.symbolic.halt = Some(panic);
        self
    }

    /// The panic bit whose halt the address sumcheck authenticates at the final
    /// PC, or `None` when it checks only validity.
    pub fn halt(&self) -> Option<bool> {
        self.symbolic.halt
    }

    /// Returns the earlier low-variable-first points used by public bytecode folds.
    pub fn public_points(&self) -> &BytecodeReadPoints<F> {
        &self.points
    }
    /// Prepares challenge-weighted public folds at this relation's checked low-variable-first points, sharing its bit-weight table.
    /// The coefficients must be this batch's draws; point or table allocation failures return `PointsError`.
    pub fn public_weights(
        &self,
        coefficients: &BytecodeReadAddressChallenges<F>,
    ) -> Result<BytecodeWeights<F>, PointsError> {
        let family = BytecodeConsumer::present(self.configuration, self.symbolic.occupancy)
            .into_iter()
            .filter(|(_, claim)| *claim != BytecodeConsumer::Exit);
        if coefficients.exit.is_some() != self.configuration.ap()
            || !family.eq(coefficients
                .family
                .iter()
                .map(|&(coefficient, claim, _)| (coefficient, claim)))
        {
            return Err(PointsError::BytecodeConfiguration {
                configuration: self.configuration,
            });
        }
        BytecodeWeights::with_lift(
            self.configuration,
            self.extent,
            &self.points,
            coefficients,
            coefficients.consumers(),
            self.symbolic.occupancy.pair,
            Arc::clone(&self.lift),
        )
    }

    /// Consumed word, selector and update points have low-variable-first fixed coordinates followed by their upstream cycle point.
    pub fn input_points(&self) -> BytecodeReadAddressInputClaims<Vec<F>> {
        let mut points = self.points.input_points(self.configuration);
        let occupancy = self.symbolic.occupancy;
        if occupancy.advice {
            points.advice = Some(self.points.r_3.clone());
        }
        if occupancy.pair {
            let read = points::reflect_register(&self.points.a_reg, &self.points.r_4);
            points.pair = Some(self.points.r_4.clone());
            points.rs1_reflected = Some(points::reflect_register(
                self.points
                    .a_reg
                    .get(..Configuration::RV64I.log_register_count())
                    .unwrap_or_default(),
                &self.points.r_4,
            ));
            points.rs2_reflected = Some(read.clone());
            points.rd_read_reflected = Some(read);
            points.rd_write_reflected = Some(points::reflect_register(
                &self.points.a_reg,
                &self.points.r_5,
            ));
        }
        points
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for BytecodeReadAddress<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    type Symbolic = BytecodeReadAddressSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    /// Draws the seventeen native coefficients, then the consumer coefficients
    /// in tag order, then the straddle coefficients if the batch has straddle claims.
    fn draw_challenges<T: FieldTranscript<F>>(
        &self,
        transcript: &mut T,
    ) -> Result<BytecodeReadAddressChallenges<F>, VerifierError> {
        let native = (0..17)
            .map(|_| transcript.challenge())
            .collect::<Result<Vec<_>, _>>()?;
        let mut challenges =
            BytecodeReadAddressChallenges::from_transcript_values(native.into_iter())?;
        for (coefficient, claim) in
            BytecodeConsumer::present(self.configuration, self.symbolic.occupancy)
        {
            let value = transcript.challenge()?;
            if claim == BytecodeConsumer::Exit {
                challenges.exit = Some(value);
            } else {
                challenges.family.push((coefficient, claim, value));
            }
        }
        challenges.straddle = self.straddle.map(|_| transcript.challenge()).transpose()?;
        Ok(challenges)
    }
    fn wire_output_openings(&self) -> BTreeSet<OpeningId> {
        // The remaining lanes feed batch `reduce.cycles`'s weights and the static opening.
        BytecodeReadAddressOutputClaims::<F>::opening_ids(SHEET_COLUMNS).collect()
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &BytecodeReadAddressInputClaims<Vec<F>>,
    ) -> Result<BytecodeReadAddressOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(VerifierError::StageClaimSumcheckFailed {
                stage: "BytecodeReadAddress".to_owned(),
                reason: PointsError::Dimension {
                    expected: self.rounds(),
                    actual: point.len(),
                }
                .to_string(),
            });
        }
        Ok(BytecodeReadAddressOutputClaims {
            address_claim: point.to_vec(),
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
        challenges: &BytecodeReadAddressChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::BytecodeReadAddress(BytecodeAddressDerived::EntryPc) => Ok(self.entry_pc),
            DerivedId::BytecodeReadAddress(BytecodeAddressDerived::FinalPc) => Ok(self.final_pc),
            DerivedId::BytecodeReadAddress(BytecodeAddressDerived::StraddleFold) => self
                .straddle
                .zip(challenges.straddle)
                .map(|(value, weight)| value * weight)
                .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    fn expected_output(
        &self,
        _inputs: &BytecodeReadAddressInputClaims<Vec<F>>,
        values: &BytecodeReadAddressOutputClaims<F>,
        points: &BytecodeReadAddressOutputClaims<Vec<F>>,
        challenges: &BytecodeReadAddressChallenges<F>,
    ) -> Result<F, VerifierError> {
        let id = ChallengeId::BytecodeReadAddress(BytecodeChallenge::Kappa);
        let kappa = challenges
            .resolve_challenge(&id)
            .ok_or(VerifierError::MissingStageClaimChallenge { id: id.into() })?;
        let eq_final = self.eq_final(&points.address_claim)?;
        self.symbolic.output_value(
            (values.address_claim, kappa, eq_final),
            F::zero(),
            |lane| {
                values.columns.get(lane).copied().ok_or_else(|| {
                    VerifierError::MissingOpeningClaim {
                        id: BytecodeReadAddressOutputClaims::<F>::column_id(lane).into(),
                    }
                })
            },
            Self::halt_coefficient,
        )
    }

    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &BytecodeReadAddressInputClaims<Vec<F>>,
        outputs: &BytecodeReadAddressOutputClaims<Vec<F>>,
        _challenges: &BytecodeReadAddressChallenges<F>,
    ) -> Result<F, VerifierError> {
        if *id == DerivedId::BytecodeReadAddress(BytecodeAddressDerived::EqFinal) {
            return self.eq_final(&outputs.address_claim);
        }
        if let DerivedId::BytecodeReadAddress(BytecodeAddressDerived::HaltCoefficient(code)) = *id {
            return Ok(Self::halt_coefficient(code));
        }
        Err(VerifierError::MissingStageClaimDerived { id: (*id).into() })
    }
}

impl<F: JoltField> DimensionedRelation<F> for BytecodeReadAddress<F> {
    type Dimensions = (usize, Configuration);

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        BytecodeReadAddressSymbolic::new(dimensions)
    }

    fn dimensions(_log_T: usize, layout: &Layout) -> Self::Dimensions {
        (layout.log_K_bytecode(), layout.configuration())
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "the draw comparison reads a bounded stream and fails by assertions"
)]
mod tests {
    use super::*;
    use crate::public::routes::SHORT_VARIABLES;
    use crate::transcript::recorded_fixture;
    use binary_jolt_arith::Addon;
    use jolt_field::{Zero, F128};

    fn zero_points(configuration: Configuration) -> BytecodeReadPoints<F128> {
        BytecodeReadPoints::configured(
            configuration,
            &[F128::zero(); SHORT_VARIABLES],
            vec![F128::zero(); configuration.log_register_count()],
            vec![F128::zero(); 3],
            vec![F128::zero(); 3],
            vec![F128::zero(); 3],
        )
        .unwrap()
    }

    // keep: (e) bytecode openings omit retired lanes and reject mismatched points or coefficients
    #[test]
    fn port_bytecode_openings_omit_retired_memory_lanes_and_reject_bad_points() {
        let mixed = Configuration::RV64I
            .with(Addon::Xkeccak)
            .with(Addon::Xbigint);
        for configuration in Configuration::ALL.into_iter().chain([mixed]) {
            let relation =
                BytecodeReadAddress::for_geometry(6, zero_points(configuration), configuration)
                    .unwrap()
                    .with_occupancy(FamilyOccupancy {
                        bigint: configuration.xbigint(),
                        ..FamilyOccupancy::EMPTY
                    });
            let mut transcript = recorded_fixture(b"memory-consumers");
            let mut challenges = relation.draw_challenges(&mut transcript).unwrap();
            let consumers = challenges.consumers();
            assert!(
                consumers.iter().all(|(claim, _)| matches!(
                    claim,
                    BytecodeConsumer::Exit | BytecodeConsumer::Advice
                )),
                "{configuration}: {consumers:?}"
            );
            challenges.capture = Some(F128::zero());
            assert_eq!(
                relation.public_weights(&challenges).err().unwrap(),
                PointsError::BytecodeConfiguration { configuration }
            );
            let mut short = zero_points(configuration);
            let _coordinate = short.a_reg.pop();
            assert_eq!(
                BytecodeReadAddress::for_geometry(6, short, configuration)
                    .err()
                    .unwrap(),
                PointsError::Dimension {
                    expected: configuration.log_register_count(),
                    actual: configuration.log_register_count() - 1,
                }
            );
        }
    }

    // keep: (d) native and consumer draws keep their order with no capture draw
    #[test]
    fn bytecode_coefficients_follow_transcript_order_without_capture() {
        let mul = [BytecodeConsumer::Advice];
        for (configuration, consumers) in [
            (Configuration::RV64I, vec![]),
            (Configuration::RV64I.with(Addon::Zicclsm), vec![]),
            (Configuration::RV64I.with(Addon::M), mul.to_vec()),
            (
                Configuration::RV64I.with(Addon::Xgf128),
                vec![BytecodeConsumer::Exit, BytecodeConsumer::Advice],
            ),
            (
                Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm),
                mul.to_vec(),
            ),
        ] {
            let extra = consumers.len();
            let relation =
                BytecodeReadAddress::for_geometry(6, zero_points(configuration), configuration)
                    .unwrap();
            let mut transcript = recorded_fixture(b"bytecode-coefficients");
            let challenges = relation.draw_challenges(&mut transcript).unwrap();
            let mut raw = recorded_fixture(b"bytecode-coefficients");
            let draws = (0..18 + extra)
                .map(|_| raw.challenge().unwrap())
                .collect::<Vec<F128>>();
            assert_eq!(
                [challenges.imm, challenges.store, challenges.kappa],
                [draws[0], draws[13], draws[16]],
                "{configuration}"
            );
            let expected = consumers
                .iter()
                .copied()
                .zip(draws[17..].iter().copied())
                .collect::<Vec<_>>();
            assert_eq!(challenges.consumers(), expected, "{configuration}");
            assert_eq!(
                challenges.exit,
                configuration.ap().then(|| draws[17]),
                "{configuration}"
            );
            assert_eq!(challenges.capture, None, "{configuration}");
            assert!(
                relation.public_weights(&challenges).is_ok(),
                "{configuration}"
            );
            let next: F128 = transcript.challenge().unwrap();
            assert_eq!(next, draws[17 + extra], "{configuration}");
        }
    }
}
