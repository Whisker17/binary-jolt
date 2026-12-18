//! The register and RAM evaluations share their store and increment cells.

pub use crate::claims::val_evaluation::{
    RamValEvaluationChallenges, RamValEvaluationInputClaims, RamValEvaluationOutputClaims,
    RegistersValEvaluationChallenges, RegistersValEvaluationInputClaims,
    RegistersValEvaluationOutputClaims,
};
use crate::stages::memory::read::verify::evaluate_output;
use crate::claims::val_evaluation::{RamValEvaluationSymbolic, RegistersValEvaluationSymbolic};
use crate::ids::{
    CommittedPolynomial, DerivedId, OpeningId, RamValEvaluationDerived, RelationId,
    ValEvaluationDerived, VirtualPolynomial, FAMILY};
use crate::points::{self, PointsError};
use crate::proof::DimensionedRelation;
use crate::stages::memory::read::RamPortPlan;
use binary_jolt_arith::{Configuration, Layout, MIN_LOG_K_RAM};
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_field::JoltField;
use jolt_transcript::FieldTranscript;
use jolt_verifier::{stages::relations::ConcreteSumcheck, VerifierError};

fn term_error(error: PointsError) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "memory.value".to_owned(),
        reason: error.to_string(),
    }
}

/// Register-state evaluation reduced over low-variable-first cycles at the verified batch `memory.read` address and bit points.
/// `new` checks the configured number of register and six bit coordinates; the batch constructor checks their shared cycle geometry.
#[derive(Clone)]
pub struct RegistersValEvaluation<F: JoltField> {
    symbolic: RegistersValEvaluationSymbolic,
    a_reg: Vec<F>,
    r_bit: Vec<F>,
    r_4: Vec<F>,
    initial: F,
    final_state: Option<F>,
}
impl<F: JoltField> RegistersValEvaluation<F> {
    /// Checks the configured number of register and six bit coordinates, returning `PointsError` on mismatch.
    /// The caller supplies batch `memory.read`'s cycle point; `MemoryValueBatchSumchecks::new` checks its trace width and shared geometry.
    pub fn new(
        configuration: Configuration,
        a_reg: Vec<F>,
        r_bit: Vec<F>,
        r_4: Vec<F>,
    ) -> Result<Self, PointsError> {
        for (point, expected) in [(&a_reg, configuration.log_register_count()), (&r_bit, 6)] {
            if point.len() != expected {
                return Err(PointsError::Dimension {
                    expected,
                    actual: point.len(),
                });
            }
        }
        Ok(Self {
            symbolic: Self::symbolic_with(r_4.len()),
            a_reg,
            r_bit,
            r_4,
            initial: F::zero(),
            final_state: None,
        })
    }
    pub(crate) fn with_pair_writes(mut self, occupied: bool) -> Self {
        self.symbolic.pair = occupied;
        self
    }

    pub fn has_pair_writes(&self) -> bool {
        self.symbolic.pair
    }

    /// Binds the public register endpoints at the existing address and bit point.
    pub fn with_boundaries(mut self, initial: F, final_state: Option<F>) -> Self {
        self.initial = initial;
        self.final_state = final_state;
        self
    }

    /// The final configured register-address coordinates of the RAM point verified by batch `memory.read`.
    pub fn a_reg(&self) -> &[F] {
        &self.a_reg
    }
    /// The six low-variable-first bit coordinates shared with batches `router.slots` and `memory.read`.
    pub fn r_bit(&self) -> &[F] {
        &self.r_bit
    }
    /// The low-variable-first cycle point verified by batch `memory.read`.
    pub fn r_4(&self) -> &[F] {
        &self.r_4
    }
    /// The consumed register-value point in address-then-bit-then-cycle order, low variable first.
    pub fn input_points(&self) -> RegistersValEvaluationInputClaims<Vec<F>> {
        RegistersValEvaluationInputClaims {
            registers_val: self
                .a_reg
                .iter()
                .chain(&self.r_bit)
                .chain(&self.r_4)
                .copied()
                .collect(),
        }
    }
}
impl<F: JoltField> ConcreteSumcheck<F> for RegistersValEvaluation<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    fn draw_challenges<T: FieldTranscript<F>>(
        &self,
        transcript: &mut T,
    ) -> Result<RegistersValEvaluationChallenges<F>, VerifierError> {
        if self.final_state.is_some() {
            Ok(RegistersValEvaluationChallenges {
                val_coefficient: transcript.challenge()?,
                final_coefficient: transcript.challenge()?,
            })
        } else {
            Ok(RegistersValEvaluationChallenges {
                val_coefficient: F::one(),
                final_coefficient: F::zero(),
            })
        }
    }

    #[expect(clippy::wildcard_enum_match_arm, reason = "foreign terms fail closed")]
    fn derive_input_term(
        &self,
        id: &DerivedId,
        _challenges: &RegistersValEvaluationChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::RegistersValEvaluation(ValEvaluationDerived::RegistersInitial) => Ok(self.initial),
            DerivedId::RegistersValEvaluation(ValEvaluationDerived::RegistersFinal) => {
                Ok(self.final_state.unwrap_or_else(F::zero))
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }

    type Symbolic = RegistersValEvaluationSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RegistersValEvaluationInputClaims<Vec<F>>,
    ) -> Result<RegistersValEvaluationOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(RegistersValEvaluationOutputClaims {
            rd_reflected: self.has_pair_writes().then(|| points::reflect_register(&self.a_reg, point)),
            inc_hi: self.has_pair_writes().then(|| self.r_bit.iter().chain(point).copied().collect()),
            rd_wa: self.a_reg.iter().chain(point).copied().collect(),
            store: point.to_vec(),
            inc: self.r_bit.iter().chain(point).copied().collect(),
        })
    }
    fn expected_output(
        &self,
        input_points: &RegistersValEvaluationInputClaims<Vec<F>>,
        output_values: &RegistersValEvaluationOutputClaims<F>,
        output_points: &RegistersValEvaluationOutputClaims<Vec<F>>,
        challenges: &RegistersValEvaluationChallenges<F>,
    ) -> Result<F, VerifierError> {
        evaluate_output(
            &self.symbolic.output_expression::<F>(),
            output_values,
            challenges,
            |id| self.derive_output_term(id, input_points, output_points, challenges),
        )
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &RegistersValEvaluationInputClaims<Vec<F>>,
        outputs: &RegistersValEvaluationOutputClaims<Vec<F>>,
        _challenges: &RegistersValEvaluationChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::RegistersValEvaluation(ValEvaluationDerived::Lt) => {
                points::lt(&outputs.store, &self.r_4).map_err(term_error)
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
}

/// RAM-state and final-state evaluations reduced over low-variable-first cycles at verified batch `memory.read` address and bit points.
/// The input evaluation must be computed from checked public input words at those same points.
#[derive(Clone)]
pub struct RamValEvaluation<F: JoltField> {
    symbolic: RamValEvaluationSymbolic,
    a_ram: Vec<F>,
    r_bit: Vec<F>,
    r_4: Vec<F>,
    ram_initial_input: F,
    snapshot_input: Option<F>,
    snapshot_output: Option<F>,
    protection_weight: Option<F>,
    ports: RamPortPlan,
}
impl<F: JoltField> RamValEvaluation<F> {
    /// Checks at least `MIN_LOG_K_RAM` RAM address coordinates and six bit coordinates, returning `PointsError` on mismatch.
    /// The caller supplies batch `memory.read`'s cycle point and checked public-input evaluation; the batch constructor validates shared geometry.
    pub fn new(
        a_ram: Vec<F>,
        r_bit: Vec<F>,
        r_4: Vec<F>,
        ram_initial_input: F,
    ) -> Result<Self, PointsError> {
        if a_ram.len() < MIN_LOG_K_RAM {
            return Err(PointsError::Dimension {
                expected: MIN_LOG_K_RAM,
                actual: a_ram.len(),
            });
        }
        if r_bit.len() != 6 {
            return Err(PointsError::Dimension {
                expected: 6,
                actual: r_bit.len(),
            });
        }
        Ok(Self {
            symbolic: Self::symbolic_with(r_4.len()),
            a_ram,
            r_bit,
            r_4,
            ram_initial_input,
            snapshot_input: None,
            snapshot_output: None,
            protection_weight: None,
            ports: RamPortPlan::default(),
        })
    }
    /// Selects the RAM boundary sources authenticated by the snapshot certificates.
    pub fn with_snapshots(mut self, input: Option<F>, output: Option<F>) -> Self {
        self.symbolic = self
            .symbolic
            .with_snapshots(input.is_some(), output.is_some());
        self.snapshot_input = input;
        self.snapshot_output = output;
        self
    }

    /// Selects Z as the read input and adds its history-only correction, with
    /// weight gamma times the checked protection mask at this RAM address point.
    pub fn with_protection_weight(mut self, weight: F) -> Self {
        self.symbolic = self.symbolic.with_protection();
        self.protection_weight = Some(weight);
        self
    }

    pub fn protection_weight(&self) -> Option<F> {
        self.protection_weight
    }

    /// Adds `WA_P(a_ram,b,r_5)` per writing family of `plan` to the history and final terms.
    pub(crate) fn with_port_plan(mut self, plan: &RamPortPlan) -> Self {
        self.symbolic = self
            .symbolic
            .with_port_writes(plan.fields(false).value_writers);
        self.ports = plan.clone();
        self
    }

    pub fn ports(&self) -> &RamPortPlan {
        &self.ports
    }

    /// Adds the authenticated non-image genesis contribution at the same address and bit point.
    pub(crate) fn with_advice_eval(mut self, evaluation: Option<F>) -> Self {
        if let Some(evaluation) = evaluation {
            self.ram_initial_input += evaluation;
        }
        self
    }

    /// The low-variable-first RAM address point verified by batch `memory.read`.
    pub fn a_ram(&self) -> &[F] {
        &self.a_ram
    }
    /// The six low-variable-first bit coordinates shared with batches `router.slots` and `memory.read`.
    pub fn r_bit(&self) -> &[F] {
        &self.r_bit
    }
    /// The low-variable-first cycle point verified by batch `memory.read`.
    pub fn r_4(&self) -> &[F] {
        &self.r_4
    }
    /// Consumed RAM-value points in address-then-bit-then-cycle order; final RAM omits the cycle coordinates.
    pub fn input_points(&self) -> RamValEvaluationInputClaims<Vec<F>> {
        let final_point: Vec<_> = self.a_ram.iter().chain(&self.r_bit).copied().collect();
        RamValEvaluationInputClaims {
            ram_val: final_point.iter().chain(&self.r_4).copied().collect(),
            ram_final: final_point.clone(),
            ram_initial_image: final_point,
        }
    }
}
impl<F: JoltField> ConcreteSumcheck<F> for RamValEvaluation<F> {
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    type Symbolic = RamValEvaluationSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);
    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &RamValEvaluationInputClaims<Vec<F>>,
    ) -> Result<RamValEvaluationOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        let port_wa: Vec<F> = self.a_ram.iter().chain(&self.r_bit).chain(point).copied().collect();
        Ok(RamValEvaluationOutputClaims {
            port_wa: vec![port_wa; self.ports.writers().count()],
            ..RamValEvaluationOutputClaims::native(
                self.a_ram.iter().chain(point).copied().collect(),
                point.to_vec(),
                self.r_bit.iter().chain(point).copied().collect(),
            )
        })
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_input_term(
        &self,
        id: &DerivedId,
        _challenges: &RamValEvaluationChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::RamValEvaluation(RamValEvaluationDerived::RamInitialInput) => Ok(self.ram_initial_input),
            DerivedId::RamValEvaluation(RamValEvaluationDerived::RamInitialSnapshot) => self
                .snapshot_input
                .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
            DerivedId::RamValEvaluation(RamValEvaluationDerived::RamFinalSnapshot) => self
                .snapshot_output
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
        _inputs: &RamValEvaluationInputClaims<Vec<F>>,
        outputs: &RamValEvaluationOutputClaims<Vec<F>>,
        _challenges: &RamValEvaluationChallenges<F>,
    ) -> Result<F, VerifierError> {
        match id {
            DerivedId::RamValEvaluation(RamValEvaluationDerived::Lt) => {
                points::lt(&outputs.store, &self.r_4).map_err(term_error)
            }
            DerivedId::RamValEvaluation(RamValEvaluationDerived::ProtectionWeight) => self
                .protection_weight
                .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
            DerivedId::RamValEvaluation(RamValEvaluationDerived::EqReadCycle) => {
                points::eq(&self.r_4, &outputs.store).map_err(term_error)
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    fn aliased_output_openings() -> Vec<(OpeningId, OpeningId)> {
        vec![
            (
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::Store,
                    RelationId::RamValEvaluation,
                ),
                OpeningId::virtual_polynomial(
                    VirtualPolynomial::Store,
                    RelationId::RegistersValEvaluation,
                ),
            ),
            (
                OpeningId::committed(CommittedPolynomial::Inc, RelationId::RamValEvaluation),
                OpeningId::committed(CommittedPolynomial::Inc, RelationId::RegistersValEvaluation),
            ),
        ]
    }
}

impl<F: JoltField> DimensionedRelation<F> for RegistersValEvaluation<F> {
    type Dimensions = usize;

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RegistersValEvaluationSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, _layout: &Layout) -> Self::Dimensions {
        log_T
    }
}

impl<F: JoltField> DimensionedRelation<F> for RamValEvaluation<F> {
    type Dimensions = usize;

    fn symbolic_with(dimensions: Self::Dimensions) -> Self::Symbolic {
        RamValEvaluationSymbolic::new(dimensions)
    }

    fn dimensions(log_T: usize, _layout: &Layout) -> Self::Dimensions {
        log_T
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "bounded independent relation evaluations"
)]
mod continuation_tests {
    use super::*;
    use jolt_field::{One, Zero, F128};

    // keep: (c) register claims bind nonzero initial and final boundaries
    #[test]
    fn register_boundaries_bind_nonzero_initial_and_final_values() {
        let relation = RegistersValEvaluation::new(
            Configuration::RV64I,
            vec![F128::zero(); 5],
            vec![F128::zero(); 6],
            vec![F128::zero(); 2],
        )
        .unwrap()
        .with_boundaries(F128::from_raw(7), Some(F128::from_raw(13)));
        let coefficients = RegistersValEvaluationChallenges {
            val_coefficient: F128::from_raw(3),
            final_coefficient: F128::from_raw(5),
        };
        let inputs = RegistersValEvaluationInputClaims {
            registers_val: F128::from_raw(11),
        };
        let expected = coefficients.val_coefficient * F128::from_raw(0x0b ^ 0x07)
            + coefficients.final_coefficient * F128::from_raw(0x0d ^ 0x07);
        assert_eq!(
            relation.input_claim(&inputs, &coefficients).unwrap(),
            expected
        );
        let changed = relation
            .clone()
            .with_boundaries(F128::from_raw(7), Some(F128::from_raw(12)));
        assert_eq!(
            changed.input_claim(&inputs, &coefficients).unwrap() + expected,
            coefficients.final_coefficient
        );
        let last = relation.with_boundaries(F128::from_raw(7), None);
        let unweighted = RegistersValEvaluationChallenges {
            val_coefficient: F128::one(),
            final_coefficient: F128::zero(),
        };
        assert_eq!(
            last.input_claim(&inputs, &unweighted).unwrap(),
            F128::from_raw(0x0b ^ 0x07)
        );
    }

    // keep: (c) the final register state includes writes after the read point
    #[test]
    fn register_final_identity_uses_full_cycle_weight() {
        let relation = RegistersValEvaluation::new(
            Configuration::RV64I,
            vec![F128::zero(); 5],
            vec![F128::zero(); 6],
            vec![F128::zero(); 2],
        )
        .unwrap()
        .with_boundaries(F128::zero(), Some(F128::one()));
        let coefficients = RegistersValEvaluationChallenges {
            val_coefficient: F128::from_raw(3),
            final_coefficient: F128::from_raw(5),
        };
        let inputs = relation.input_points();
        let outputs = RegistersValEvaluationOutputClaims {
            rd_wa: F128::one(),
            store: F128::zero(),
            inc: F128::one(),
            inc_hi: None,
            rd_reflected: None,
        };
        let point = vec![F128::one(); 2];
        let points = relation.derive_opening_points(&point, &inputs).unwrap();
        // Cycle 3 is not before cycle 0, but still contributes to the final state.
        assert_eq!(
            relation
                .expected_output(&inputs, &outputs, &points, &coefficients)
                .unwrap(),
            coefficients.final_coefficient
        );
    }
    // keep: (c) snapshot values set both RAM boundaries in the relation
    #[test]
    fn snapshot_values_replace_genesis_and_terminal_openings() {
        let relation = RamValEvaluation::new(
            vec![F128::zero(); 5],
            vec![F128::zero(); 6],
            vec![F128::zero(); 2],
            F128::from_raw(99),
        )
        .unwrap()
        .with_snapshots(Some(F128::from_raw(7)), Some(F128::from_raw(13)));
        let coefficients = RamValEvaluationChallenges {
            val_coefficient: F128::from_raw(3),
            final_coefficient: F128::from_raw(5),
        };
        let inputs = RamValEvaluationInputClaims {
            ram_val: F128::from_raw(11),
            ram_final: F128::from_raw(101),
            ram_initial_image: F128::from_raw(103),
        };
        let expected = coefficients.val_coefficient * F128::from_raw(0x0b ^ 0x07)
            + coefficients.final_coefficient * F128::from_raw(0x0d ^ 0x07);
        assert_eq!(
            relation.input_claim(&inputs, &coefficients).unwrap(),
            expected
        );
        let changed = relation.with_snapshots(Some(F128::from_raw(7)), Some(F128::from_raw(12)));
        assert_eq!(
            changed.input_claim(&inputs, &coefficients).unwrap() + expected,
            coefficients.final_coefficient
        );
    }

    // keep: (e) the final identity detects an omitted high RAM update
    #[test]
    fn omitted_nonzero_high_ram_word_conflicts_with_final_identity() {
        let address = vec![
            F128::zero(),
            F128::zero(),
            F128::zero(),
            F128::zero(),
            F128::zero(),
            F128::one(),
        ];
        // At word 32, a snapshot with only 32 words has zero extended value zero.
        let relation = RamValEvaluation::new(
            address,
            vec![F128::zero(); 6],
            vec![F128::zero(); 2],
            F128::zero(),
        )
        .unwrap()
        .with_snapshots(Some(F128::zero()), Some(F128::zero()));
        let coefficients = RamValEvaluationChallenges {
            val_coefficient: F128::zero(),
            final_coefficient: F128::one(),
        };
        let claims = RamValEvaluationInputClaims {
            ram_val: F128::zero(),
            ram_final: F128::zero(),
            ram_initial_image: F128::zero(),
        };
        // A single bit-zero write at word 32 gives these Boolean update cells.
        let output = RamValEvaluationOutputClaims::native(F128::one(), F128::one(), F128::one());
        let inputs = relation.input_points();
        let points = relation
            .derive_opening_points(&[F128::zero(); 2], &inputs)
            .unwrap();
        assert_eq!(
            relation.input_claim(&claims, &coefficients).unwrap(),
            F128::zero()
        );
        assert_eq!(
            relation
                .expected_output(&inputs, &output, &points, &coefficients)
                .unwrap(),
            F128::one()
        );
    }

    // keep: (c) protected writes use cycle equality and preserve the final identity
    #[test]
    fn protected_history_uses_cycle_equality_and_preserves_the_final_leg() {
        let weight = F128::from_raw(7);
        let relation = RamValEvaluation::new(
            vec![F128::zero(); 5],
            vec![F128::zero(); 6],
            vec![F128::one(), F128::zero()],
            F128::zero(),
        )
        .unwrap()
        .with_protection_weight(weight);
        assert_eq!(relation.protection_weight(), Some(weight));
        let inputs = relation.input_points();
        let output =
            RamValEvaluationOutputClaims::native(F128::zero(), F128::one(), F128::from_raw(11));
        let history = RamValEvaluationChallenges {
            val_coefficient: F128::from_raw(3),
            final_coefficient: F128::zero(),
        };
        for (cycle, expected) in [
            (
                [F128::one(), F128::zero()],
                history.val_coefficient * weight * output.inc,
            ),
            ([F128::zero(), F128::zero()], F128::zero()),
        ] {
            let points = relation.derive_opening_points(&cycle, &inputs).unwrap();
            assert_eq!(
                relation
                    .expected_output(&inputs, &output, &points, &history)
                    .unwrap(),
                expected
            );
            let final_only = RamValEvaluationChallenges {
                val_coefficient: F128::zero(),
                final_coefficient: F128::from_raw(5),
            };
            assert_eq!(
                relation
                    .expected_output(&inputs, &output, &points, &final_only)
                    .unwrap(),
                F128::zero()
            );
            let no_store = RamValEvaluationOutputClaims {
                store: F128::zero(),
                ..output.clone()
            };
            assert_eq!(
                relation
                    .expected_output(&inputs, &no_store, &points, &history)
                    .unwrap(),
                F128::zero()
            );
        }
    }

    // keep: (a) the configured protection term accepts zero as a present weight
    #[test]
    fn protected_zero_weight_remains_a_present_relation() {
        let relation = RamValEvaluation::new(
            vec![F128::zero(); 5],
            vec![F128::zero(); 6],
            vec![F128::zero(); 2],
            F128::zero(),
        )
        .unwrap()
        .with_protection_weight(F128::zero());
        assert_eq!(relation.protection_weight(), Some(F128::zero()));
        let inputs = relation.input_points();
        let points = relation
            .derive_opening_points(&[F128::zero(); 2], &inputs)
            .unwrap();
        let coefficients = RamValEvaluationChallenges {
            val_coefficient: F128::one(),
            final_coefficient: F128::zero(),
        };
        assert_eq!(
            relation
                .derive_output_term(
                    &DerivedId::RamValEvaluation(RamValEvaluationDerived::ProtectionWeight),
                    &inputs,
                    &points,
                    &coefficients,
                )
                .unwrap(),
            F128::zero()
        );
    }
}
