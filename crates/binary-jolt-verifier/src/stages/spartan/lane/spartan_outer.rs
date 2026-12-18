//! The one-lane zero-check `SpartanOuter`: the summand is
//! `eq(tau, (i, j))·(A[i, j]·B′[i, j] + C″[i, j])` over 64 rows `i` and the
//! cycles `j`, row variables first, low variable first in each part.

pub use crate::claims::spartan_outer::{SpartanOuterInputClaims, SpartanOuterOutputClaims};
use crate::stages::memory::read::verify::evaluate_output;
use crate::claims::spartan_outer::SpartanOuterSymbolic;
use crate::ids::{DerivedId, OuterDerived, FAMILY};
use crate::points::{eq, PointsError};
use crate::proof::DimensionedRelation;
use crate::statement::LOG_T_MAX;
use binary_jolt_arith::Layout;
use jolt_protocol_traits::claims::NoChallenges;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_field::JoltField;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::VerifierError;

/// Row variables of the lane: 64 rows, one per bit of a word.
pub use binary_jolt_arith::LANE_ROW_VARIABLES;

/// The derived weight `EqTau = eq(tau, ρ_1 ++ r_1)` of [`SpartanOuter`].
pub const EQ_TAU: DerivedId = DerivedId::SpartanOuter(OuterDerived::EqTau);

/// The lane zero-check: `6 + log T` rounds of degree 3, no inputs and
/// no challenges, and outputs `az`, `bz`, `cz` at `ρ_1 ++ r_1` with
/// `ρ_1 = z_1[0..6)` and `r_1 = z_1[6..6 + log T)`.
#[derive(Clone)]
pub struct SpartanOuter<F: JoltField> {
    symbolic: SpartanOuterSymbolic,
    tau: Vec<F>,
}

impl<F: JoltField> SpartanOuter<F> {
    /// Admits `log_T` in `1..=LOG_T_MAX` and a point `tau` of `6 + log_T`
    /// coordinates, row coordinates first; anything else is a `PointsError`.
    pub fn new(log_T: usize, tau: Vec<F>) -> Result<Self, PointsError> {
        if !(1..=usize::from(LOG_T_MAX)).contains(&log_T) {
            return Err(PointsError::Dimension {
                expected: usize::from(LOG_T_MAX),
                actual: log_T,
            });
        }
        let expected = LANE_ROW_VARIABLES + log_T;
        if tau.len() != expected {
            return Err(PointsError::Dimension {
                expected,
                actual: tau.len(),
            });
        }
        Ok(Self {
            symbolic: Self::symbolic_with(log_T),
            tau,
        })
    }

    /// The batch `spartan.outer` point, six row coordinates then the cycle
    /// coordinates, low variable first in each part.
    pub fn tau(&self) -> &[F] {
        &self.tau
    }

    /// The cycle exponent `log T`.
    pub fn log_T(&self) -> usize {
        self.tau.len() - LANE_ROW_VARIABLES
    }

    fn term_error(error: PointsError) -> VerifierError {
        VerifierError::StageClaimSumcheckFailed {
            stage: "SpartanOuter".to_owned(),
            reason: error.to_string(),
        }
    }
}

impl<F: JoltField> DimensionedRelation<F> for SpartanOuter<F> {
    type Dimensions = usize;

    fn symbolic_with(log_T: usize) -> Self::Symbolic {
        SpartanOuterSymbolic::new(LANE_ROW_VARIABLES + log_T)
    }

    fn dimensions(log_T: usize, _layout: &Layout) -> Self::Dimensions {
        log_T
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for SpartanOuter<F> {
    type Symbolic = SpartanOuterSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);

    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        Self::point_offset(self.rounds(), batch_num_vars)
    }

    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }

    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &SpartanOuterInputClaims<Vec<F>>,
    ) -> Result<SpartanOuterOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(Self::term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(SpartanOuterOutputClaims {
            az: point.to_vec(),
            bz: point.to_vec(),
            cz: point.to_vec(),
        })
    }

    fn expected_output(
        &self,
        input_points: &SpartanOuterInputClaims<Vec<F>>,
        output_values: &SpartanOuterOutputClaims<F>,
        output_points: &SpartanOuterOutputClaims<Vec<F>>,
        challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        evaluate_output(
            &self.symbolic().output_expression::<F>(),
            output_values,
            challenges,
            |id| self.derive_output_term(id, input_points, output_points, challenges),
        )
    }

    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &SpartanOuterInputClaims<Vec<F>>,
        outputs: &SpartanOuterOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        if *id == EQ_TAU {
            eq(self.tau(), &outputs.az).map_err(Self::term_error)
        } else {
            Err(VerifierError::MissingStageClaimDerived { id: (*id).into() })
        }
    }
}
