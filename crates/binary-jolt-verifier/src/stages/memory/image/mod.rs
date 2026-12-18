//! Batch `memory.image` reduces the committed image evaluation to its static face.

pub mod verify;
pub use verify::Output;

use crate::stages::memory::read::verify::evaluate_with;
use crate::claims::image_init::ImageInitEvalSymbolic;
pub use crate::claims::image_init::{ImageInitEvalInputClaims, ImageInitEvalOutputClaims};
use crate::commitment::StaticGeometry;
use crate::ids::{DerivedId, FamilyExpr, ImageInitDerived, FAMILY};
use crate::points::PointsError;
use crate::public::image_init;
use binary_jolt_arith::LOG_ROW_WORDS;
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use jolt_field::{JoltField, Zero, F128};
use jolt_protocol_traits::claims::NoChallenges;
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_sumcheck::{BatchMember, BatchPrelude, DegreeSchedule};
use jolt_verifier::stages::relations::{ConcreteSumcheck, SumcheckBatch};
use jolt_verifier::VerifierError;

#[derive(Clone)]
pub struct ImageInitEval<F: JoltField> {
    symbolic: ImageInitEvalSymbolic,
    output: FamilyExpr<F>,
    a_ram: Vec<F>,
    r_bit: Vec<F>,
    start: u64,
}

impl<F: JoltField> ImageInitEval<F> {
    /// Checks the image and address dimensions; statement check 6 bounds the image region.
    pub fn new(a_ram: Vec<F>, r_bit: Vec<F>, start: u64, m: usize) -> Result<Self, PointsError> {
        StaticGeometry::check_image_words(m).map_err(|expected| PointsError::Dimension {
            expected,
            actual: m,
        })?;
        if m > a_ram.len() {
            return Err(PointsError::Dimension {
                expected: a_ram.len(),
                actual: m,
            });
        }
        if r_bit.len() != 6 {
            return Err(PointsError::Dimension {
                expected: 6,
                actual: r_bit.len(),
            });
        }
        let symbolic = ImageInitEvalSymbolic::new(m);
        Ok(Self {
            output: symbolic.output_expression(),
            symbolic,
            a_ram,
            r_bit,
            start,
        })
    }

    pub fn a_ram(&self) -> &[F] {
        &self.a_ram
    }
    pub fn r_bit(&self) -> &[F] {
        &self.r_bit
    }
    pub fn start(&self) -> u64 {
        self.start
    }
    pub fn input_points(&self) -> ImageInitEvalInputClaims<Vec<F>> {
        ImageInitEvalInputClaims {
            ram_initial_image: self.a_ram.iter().chain(&self.r_bit).copied().collect(),
        }
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for ImageInitEval<F> {
    type Symbolic = ImageInitEvalSymbolic;
    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);

    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }
    fn cached_output_expression(&self) -> Option<&FamilyExpr<F>> {
        Some(&self.output)
    }
    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &ImageInitEvalInputClaims<Vec<F>>,
    ) -> Result<ImageInitEvalOutputClaims<Vec<F>>, VerifierError> {
        if point.len() != self.rounds() {
            return Err(verify::term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        // One pullback point for ShiftEq, WordWeight and every column; finish projects
        // u[2..] to the static face before it builds the opening request.
        Ok(ImageInitEvalOutputClaims {
            columns: vec![point.to_vec()],
        })
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn derive_output_term(
        &self,
        id: &DerivedId,
        _inputs: &ImageInitEvalInputClaims<Vec<F>>,
        points: &ImageInitEvalOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        let point = self.terminal_point(points)?;
        match id {
            DerivedId::ImageInitEval(ImageInitDerived::ShiftEq) => {
                image_init::shift_eq(&self.a_ram, self.start, point).map_err(verify::term_error)
            }
            DerivedId::ImageInitEval(ImageInitDerived::WordWeight(lane)) => {
                let low = point.get(..LOG_ROW_WORDS).ok_or_else(|| {
                    verify::term_error(PointsError::Dimension {
                        expected: LOG_ROW_WORDS,
                        actual: point.len(),
                    })
                })?;
                image_init::word_weights(low, &self.r_bit)
                    .map_err(verify::term_error)?
                    .get(*lane)
                    .copied()
                    .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() })
            }
            _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        }
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "foreign derived ids fail closed as missing claims"
    )]
    fn expected_output(
        &self,
        _inputs: &ImageInitEvalInputClaims<Vec<F>>,
        values: &ImageInitEvalOutputClaims<F>,
        points: &ImageInitEvalOutputClaims<Vec<F>>,
        challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        // The first two sumcheck coordinates select words within a static row;
        // they are retained in each concrete relation's terminal point below.
        let point = self.terminal_point(points)?;
        let shift =
            image_init::shift_eq(&self.a_ram, self.start, point).map_err(verify::term_error)?;
        let low = point.get(..LOG_ROW_WORDS).ok_or_else(|| {
            verify::term_error(PointsError::Dimension {
                expected: LOG_ROW_WORDS,
                actual: point.len(),
            })
        })?;
        let weights = image_init::word_weights(low, &self.r_bit).map_err(verify::term_error)?;
        evaluate_with(&self.output, values, challenges, |id| match id {
                DerivedId::ImageInitEval(ImageInitDerived::ShiftEq) => Ok(shift),
                DerivedId::ImageInitEval(ImageInitDerived::WordWeight(lane)) => weights
                    .get(*lane)
                    .copied()
                    .ok_or(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
                _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
        })
    }
}

impl<F: JoltField> ImageInitEval<F> {
    fn terminal_point<'a>(
        &self,
        points: &'a ImageInitEvalOutputClaims<Vec<F>>,
    ) -> Result<&'a [F], VerifierError> {
        let point = points
            .columns
            .first()
            .ok_or_else(|| verify::term_error(PointsError::MissingColumn { column: 0 }))?;
        if point.len() != self.rounds() {
            return Err(verify::term_error(PointsError::Dimension {
                expected: self.rounds(),
                actual: point.len(),
            }));
        }
        Ok(point)
    }
}

#[derive(SumcheckBatch)]
#[sumcheck_batch(round_encoding = "scheduled_width")]
pub struct MemoryImageBatchSumchecks<F: JoltField> {
    pub image_init_eval: ImageInitEval<F>,
}

impl MemoryImageBatchSumchecks<F128> {
    pub fn geometry_for_image(m: usize) -> Result<BatchPrelude<F128>, VerifierError> {
        StaticGeometry::check_image_words(m).map_err(|expected| {
            verify::term_error(PointsError::Dimension {
                expected,
                actual: m,
            })
        })?;
        let symbolic = ImageInitEvalSymbolic::new(m);
        BatchPrelude::try_new_scheduled(
            vec![BatchMember {
                input_claim: F128::zero(),
                coefficient: F128::zero(),
                windows: vec![(0, symbolic.rounds())],
            }],
            DegreeSchedule::binary_uniform(symbolic.rounds(), symbolic.degree()),
        )
        .map_err(|error| VerifierError::StageClaimSumcheckFailed {
            stage: "memory.image".to_owned(),
            reason: error.to_string(),
        })
    }
}
