//! Concrete registers read checking with address variables before cycles.
use super::verify::{check_read_points, evaluate_output, term_error};
use crate::claims::registers_read_checking::RegistersReadCheckingSymbolic;
pub use crate::claims::registers_read_checking::{
    RegistersReadCheckingChallenges, RegistersReadCheckingInputClaims,
    RegistersReadCheckingOutputClaims,
};
use crate::ids::{DerivedId, ReadCheckingDerived, FAMILY};
use crate::points::{self, PointsError};
use crate::proof::DimensionedRelation;
use binary_jolt_arith::{Configuration, Layout};
use jolt_field::JoltField;
use jolt_transcript::FieldTranscript;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;
use std::sync::Arc;

/// Read checking over the configured low-variable-first register address coordinates followed by cycles, at the shared batch `router.slots` bit point.
/// The read claims and their bit-then-cycle points must come from batch `router.cycles`.
#[derive(Clone)]
pub struct RegistersReadChecking<F: JoltField> {
    symbolic: RegistersReadCheckingSymbolic,
    configuration: Configuration,
    r_bit: Arc<Vec<F>>,
    r_3: Arc<Vec<F>>,
}

impl<F: JoltField> RegistersReadChecking<F> {
    /// Establishes six bit coordinates and a nonempty cycle point bounded by `LOG_T_MAX`, returning `PointsError` on mismatch.
    /// The points must be those verified by batches `router.slots` and `router.cycles`.
    pub fn new(
        configuration: Configuration,
        r_bit: Vec<F>,
        r_3: Vec<F>,
    ) -> Result<Self, PointsError> {
        Self::new_shared(configuration, Arc::new(r_bit), Arc::new(r_3))
    }

    /// Enforces `new`'s point bounds while sharing coordinates with the other batch `memory.read` members.
    pub(crate) fn new_shared(
        configuration: Configuration,
        r_bit: Arc<Vec<F>>,
        r_3: Arc<Vec<F>>,
    ) -> Result<Self, PointsError> {
        check_read_points(&r_bit, &r_3)?;
        Ok(Self {
            symbolic: Self::symbolic_with((r_3.len(), configuration)),
            configuration,
            r_bit,
            r_3,
        })
    }
    pub(crate) fn with_pair_reads(mut self, occupied: bool) -> Self {
        self.symbolic.pair = occupied;
        self
    }

    pub fn has_pair_reads(&self) -> bool {
        self.symbolic.pair
    }

    pub fn configuration(&self) -> Configuration {
        self.configuration
    }
    /// The six low-variable-first bit coordinates verified by batch `router.slots`.
    pub fn r_bit(&self) -> &[F] {
        &self.r_bit
    }
    /// The low-variable-first cycle coordinates verified by batch `router.cycles`.
    pub fn r_3(&self) -> &[F] {
        &self.r_3
    }
    /// Consumed read points in six-bit-then-cycle order, low variable first in each part.
    pub fn input_points(&self) -> RegistersReadCheckingInputClaims<Vec<F>> {
        let point: Vec<_> = self.r_bit.iter().chain(self.r_3.iter()).copied().collect();
        RegistersReadCheckingInputClaims {
            rs1_value: point.clone(),
            rs2_value: point.clone(),
            rs1_hi_value: self.has_pair_reads().then(|| point.clone()),
            rs2_hi_value: self.has_pair_reads().then(|| point.clone()),
            rd_hi_pre_value: self.has_pair_reads().then(|| point.clone()),
            rd_pre_value: point,
        }
    }
}
impl<F: JoltField> ConcreteSumcheck<F> for RegistersReadChecking<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    type Symbolic = RegistersReadCheckingSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn draw_challenges<T: FieldTranscript<F>>(
        &self,
        transcript: &mut T,
    ) -> Result<RegistersReadCheckingChallenges<F>, VerifierError> {
        let rs1 = transcript.challenge()?;
        let rs2 = transcript.challenge()?;
        let rd = transcript.challenge()?;
        let mut draw = || self.has_pair_reads().then(|| transcript.challenge()).transpose();
        Ok(RegistersReadCheckingChallenges {
            rs1,
            rs2,
            rd,
            rs1_hi: draw()?,
            rs2_hi: draw()?,
            rd_hi: draw()?,
        })
    }

    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RegistersReadCheckingInputClaims<Vec<F>>,
    ) -> Result<RegistersReadCheckingOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        let address = point
            .get(..self.configuration.log_register_count())
            .ok_or_else(|| {
                term_error(PointsError::Dimension {
                    expected: self.configuration.log_register_count(),
                    actual: point.len(),
                })
            })?;
        let cycle = point
            .get(self.configuration.log_register_count()..)
            .ok_or_else(|| {
                term_error(PointsError::Dimension {
                    expected: self.configuration.log_register_count(),
                    actual: point.len(),
                })
            })?;
        let reflected = self.has_pair_reads().then(|| points::reflect_register(address, cycle));
        Ok(RegistersReadCheckingOutputClaims {
            pair: reflected.as_ref().map(|_| cycle.to_vec()),
            rs1_reflected: reflected.clone(),
            rs2_reflected: reflected.clone(),
            rd_reflected: reflected,
            rs1_ra: address
                .iter()
                .take(Configuration::RV64I.log_register_count())
                .chain(cycle)
                .copied()
                .collect(),
            rs2_ra: point.to_vec(),
            rd_wa: point.to_vec(),
            registers_val: address
                .iter()
                .chain(self.r_bit.iter())
                .chain(cycle)
                .copied()
                .collect(),
        })
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &RegistersReadCheckingInputClaims<Vec<F>>,
        outputs: &RegistersReadCheckingOutputClaims<Vec<F>>,
        _challenges: &RegistersReadCheckingChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::RegistersReadChecking(ReadCheckingDerived::EqCycle) => {
                let point = outputs
                    .rs2_ra
                    .get(self.configuration.log_register_count()..)
                    .ok_or_else(|| {
                        term_error(PointsError::Dimension {
                            expected: self.rounds(),
                            actual: outputs.rs2_ra.len(),
                        })
                    })?;
                points::eq(&self.r_3, point).map_err(term_error)
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    fn expected_output(
        &self,
        inputs: &RegistersReadCheckingInputClaims<Vec<F>>,
        values: &RegistersReadCheckingOutputClaims<F>,
        outputs: &RegistersReadCheckingOutputClaims<Vec<F>>,
        challenges: &RegistersReadCheckingChallenges<F>,
    ) -> Result<F, VerifierError> {
        evaluate_output(
            &self.symbolic.output_expression(),
            values,
            challenges,
            |id| self.derive_output_term(id, inputs, outputs, challenges),
        )
    }
}

impl<F: JoltField> DimensionedRelation<F> for RegistersReadChecking<F> {
    type Dimensions = (usize, Configuration);

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RegistersReadCheckingSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, layout: &Layout) -> Self::Dimensions {
        (log_T, layout.configuration())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests evaluate literal Boolean tables"
)]
mod tests {
    use super::*;
    use crate::points::to_high_to_low;
    use crate::stages::memory::read::RamReadChecking;
    use crate::stages::memory::value::RegistersValEvaluation;
    use jolt_field::{One, Ring, Zero, F128};
    use jolt_poly::Polynomial;

    // keep: (e) register openings reject incompatible configured domain widths
    #[test]
    fn configured_register_openings_use_their_native_domains() {
        let bit = vec![F128::from_raw(17); 6];
        let cycle = vec![F128::from_raw(23), F128::from_raw(29)];
        for configuration in Configuration::ALL {
            let hidden = configuration.log_register_count() > 5;
            let address_bits = if hidden { 6 } else { 5 };
            let admitted =
                Layout::new_with_configuration(1, address_bits, 0, configuration).unwrap();
            assert!(RamReadChecking::new(&admitted, bit.clone(), cycle.clone()).is_ok());
            let too_small =
                Layout::new_with_configuration(1, address_bits - 1, 0, configuration).unwrap();
            assert!(matches!(
                RamReadChecking::new(&too_small, bit.clone(), cycle.clone()),
                Err(PointsError::Dimension { expected, actual })
                    if expected == address_bits && actual == address_bits - 1
            ));
            let relation =
                RegistersReadChecking::new(configuration, bit.clone(), cycle.clone()).unwrap();
            assert_eq!(relation.rounds(), address_bits + 2);
            assert_eq!(
                relation.instance_point_offset(10).unwrap(),
                8 - address_bits
            );
            let challenges = RegistersReadCheckingChallenges {
                rs1: F128::from_raw(37),
                rs2: F128::from_raw(41),
                rd: F128::from_raw(43),
                rs1_hi: None,
                rs2_hi: None,
                rd_hi: None,
            };
            for high in [F128::zero(), F128::one(), F128::from_raw(47)] {
                let mut address = (0..address_bits)
                    .map(|i| F128::from_raw(53 + i as u128))
                    .collect::<Vec<_>>();
                if hidden {
                    address[5] = high;
                }
                let terminal_cycle = [F128::from_raw(61), F128::from_raw(67)];
                let point = address
                    .iter()
                    .chain(&terminal_cycle)
                    .copied()
                    .collect::<Vec<_>>();
                let outputs = relation
                    .derive_opening_points(&point, &relation.input_points())
                    .unwrap();
                assert_eq!(
                    outputs.rs1_ra,
                    address[..5]
                        .iter()
                        .chain(&terminal_cycle)
                        .copied()
                        .collect::<Vec<_>>()
                );
                assert_eq!(outputs.rs2_ra, point);
                assert_eq!(outputs.rd_wa, point);
                assert_eq!(
                    outputs.registers_val,
                    address
                        .iter()
                        .chain(&bit)
                        .chain(&terminal_cycle)
                        .copied()
                        .collect::<Vec<_>>()
                );
                let evaluate = |table: Vec<F128>, point: &[F128]| {
                    Polynomial::new(table).evaluate(&to_high_to_low(point))
                };
                let count = 1 << address_bits;
                let rs1 = [0, 31, 7, 19];
                let rs2 = if hidden {
                    [32, 33, 34, 36]
                } else {
                    [0, 31, 7, 19]
                };
                let rd = [0, count - 1, 3, count - 2];
                let selector = |names: &[usize; 4], domain| {
                    names
                        .iter()
                        .flat_map(|&name| {
                            (0..domain).map(move |k| F128::from_u64(u64::from(k == name)))
                        })
                        .collect::<Vec<_>>()
                };
                let values = RegistersReadCheckingOutputClaims {
                    pair: None,
                    rs1_reflected: None,
                    rs2_reflected: None,
                    rd_reflected: None,
                    rs1_ra: evaluate(selector(&rs1, 32), &outputs.rs1_ra),
                    rs2_ra: evaluate(selector(&rs2, count), &outputs.rs2_ra),
                    rd_wa: evaluate(selector(&rd, count), &outputs.rd_wa),
                    registers_val: F128::from_raw(71),
                };
                let zero_extended = evaluate(selector(&rs1, count), &point);
                let equality = (cycle[0] + terminal_cycle[0] + F128::one())
                    * (cycle[1] + terminal_cycle[1] + F128::one());
                let expected = equality
                    * (challenges.rs1 * zero_extended
                        + challenges.rs2 * values.rs2_ra
                        + challenges.rd * values.rd_wa)
                    * values.registers_val;
                assert_eq!(
                    relation
                        .expected_output(&relation.input_points(), &values, &outputs, &challenges)
                        .unwrap(),
                    expected
                );
                assert!(RegistersValEvaluation::new(
                    configuration,
                    address.clone(),
                    bit.clone(),
                    cycle.clone()
                )
                .is_ok());
                address.push(F128::zero());
                assert!(matches!(
                    RegistersValEvaluation::new(configuration, address, bit.clone(), cycle.clone()),
                    Err(PointsError::Dimension { .. })
                ));
            }
        }
    }
}
