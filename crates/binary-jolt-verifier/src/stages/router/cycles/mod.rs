//! Batch `router.cycles` binds all five router cycle relations at one cycle point.
//! Coverage needs no member: `verify::check_advice_coverage` checks it at `r_3`.

pub mod ports;
pub mod router_cycle;
pub mod straddle;
pub mod verify;
pub use verify::Output;

use crate::points::PointsError;
use crate::proof::LinkPresence;
use crate::statement::{FamilyDescriptor, LOG_T_MAX};
use binary_jolt_arith::Layout;
use jolt_field::{JoltField, Zero, F128};
use jolt_protocol_traits::claims::OutputClaims;
use jolt_transcript::FieldTranscript;
use jolt_transcript::Transcript;
use jolt_verifier::stages::relations::{ConcreteSumcheck, SumcheckBatch};
use jolt_verifier::VerifierError;
pub use router_cycle::{
    RouterCycleBranch, RouterCycleBranchInputClaims, RouterCycleBranchOutputClaims,
    RouterCycleCompare, RouterCycleCompareInputClaims, RouterCycleCompareOutputClaims,
    RouterCycleMemory, RouterCycleMemoryInputClaims, RouterCycleMemoryOutputClaims,
    RouterCycleShift, RouterCycleShiftInputClaims, RouterCycleShiftOutputClaims,
    RouterCycleVariant, RouterCycleVariantInputClaims, RouterCycleVariantOutputClaims,
};
use std::sync::Arc;

/// Generated member order and low-variable-first geometry of this batch.
#[derive(SumcheckBatch)]
#[sumcheck_batch(
    round_encoding = "scheduled_width",
    no_draw_challenges,
    no_opening_values,
    no_output_shape
)]
pub struct RouterCyclesBatchSumchecks<F: JoltField> {
    pub variant: RouterCycleVariant<F>,
    pub shift: RouterCycleShift<F>,
    pub memory: RouterCycleMemory<F>,
    pub compare: RouterCycleCompare<F>,
    pub branch: RouterCycleBranch<F>,
}

macro_rules! append_member_openings {
    ($out:expr, $field:ty, $relation:ident, $claims:expr) => {{
        let aliases = $relation::<$field>::aliased_output_openings();
        $out.extend(
            $claims
                .canonical_order()
                .into_iter()
                .zip($claims.opening_values())
                .filter_map(|(id, value)| {
                    (!aliases.iter().any(|(alias, _)| *alias == id)).then_some(value)
                }),
        );
    }};
}

impl RouterCyclesBatchSumchecks<F128> {
    /// Absorbs the batch's output claims by the canonical rule.
    pub fn append_output_claims<T: Transcript>(
        &self,
        transcript: &mut T,
        claims: &RouterCyclesBatchOutputClaims<F128>,
    ) {
        crate::stages::append_output_values(transcript, &self.opening_values(claims));
    }
}

impl<F: JoltField> RouterCyclesBatchSumchecks<F> {
    pub fn opening_values(&self, claims: &RouterCyclesBatchOutputClaims<F>) -> Vec<F> {
        let mut out = Vec::new();
        Self::append_routers(claims, &mut out);
        out
    }

    fn append_routers(claims: &RouterCyclesBatchOutputClaims<F>, out: &mut Vec<F>) {
        append_member_openings!(out, F, RouterCycleVariant, claims.variant);
        append_member_openings!(out, F, RouterCycleShift, claims.shift);
        append_member_openings!(out, F, RouterCycleMemory, claims.memory);
        append_member_openings!(out, F, RouterCycleCompare, claims.compare);
        append_member_openings!(out, F, RouterCycleBranch, claims.branch);
    }

    pub fn output_claim_count(&self) -> usize {
        self.variant.wire_output_openings().len()
            + self.shift.wire_output_openings().len()
            + self.memory.wire_output_openings().len()
            + self.compare.wire_output_openings().len()
            + self.branch.wire_output_openings().len()
    }

    pub fn validate_output_claims(
        &self,
        claims: &RouterCyclesBatchOutputClaims<F>,
    ) -> Result<(), VerifierError> {
        use jolt_verifier::stages::relations::validate_member_output_shape;
        validate_member_output_shape(&self.variant, &claims.variant)?;
        validate_member_output_shape(&self.shift, &claims.shift)?;
        validate_member_output_shape(&self.memory, &claims.memory)?;
        validate_member_output_shape(&self.compare, &claims.compare)?;
        validate_member_output_shape(&self.branch, &claims.branch)?;
        Ok(())
    }

    /// Checks the low-variable-first short slots `x`, returning `PointsError` for an invalid width.
    /// This constructor does not bound `r_1`; `verify::from_upstream` checks its trace width and `for_geometry` checks the supplied trace exponent.
    pub fn new(layout: &Layout, r_1: Vec<F>, x: Vec<F>) -> Result<Self, PointsError> {
        let r_1 = Arc::new(r_1);
        let x = Arc::new(x);
        Ok(Self {
            variant: RouterCycleVariant::new_shared(layout, Arc::clone(&r_1), Arc::clone(&x))?,
            shift: RouterCycleShift::new_shared(layout, Arc::clone(&r_1), Arc::clone(&x))?,
            memory: RouterCycleMemory::new_shared(layout, Arc::clone(&r_1), Arc::clone(&x))?,
            compare: RouterCycleCompare::new_shared(layout, Arc::clone(&r_1), Arc::clone(&x))?,
            branch: RouterCycleBranch::new_shared(layout, r_1, x)?,
        })
    }
    pub fn with_families(
        layout: &Layout,
        r_1: Vec<F>,
        x: Vec<F>,
        descriptor: &FamilyDescriptor,
    ) -> Result<Self, PointsError> {
        let mut batch = Self::new(layout, r_1, x)?;
        let presence = LinkPresence::of_families(descriptor);
        if presence.straddle.contains(&true) {
            batch.variant.set_straddle_presence(presence.straddle)?;
        }
        if presence.zicclsm {
            batch.memory.set_straddle_load();
        }
        if presence.advice() {
            batch.variant.set_advice();
        }
        Ok(batch)
    }
    pub fn input_points(&self) -> Result<RouterCyclesBatchInputPoints<F>, PointsError> {
        Ok(RouterCyclesBatchInputPoints {
            variant: self.variant.input_points()?,
            shift: self.shift.input_points()?,
            memory: self.memory.input_points()?,
            compare: self.compare.input_points()?,
            branch: self.branch.input_points()?,
        })
    }

    pub fn draw_challenges<T: FieldTranscript<F>>(
        &self,
        transcript: &mut T,
    ) -> Result<RouterCyclesBatchChallenges<F>, VerifierError> {
        Ok(RouterCyclesBatchChallenges {
            variant: self.variant.draw_challenges(transcript)?,
            shift: self.shift.draw_challenges(transcript)?,
            memory: self.memory.draw_challenges(transcript)?,
            compare: self.compare.draw_challenges(transcript)?,
            branch: self.branch.draw_challenges(transcript)?,
        })
    }
}

use crate::proof::batch_geometry;
router_cycles_batch_sumchecks_members!(batch_geometry);

impl RouterCyclesBatchSumchecks<F128> {
    /// Constructs bounded zero short and cycle points solely to read the canonical router member geometry.
    /// Invalid point dimensions return `PointsError`.
    pub fn for_geometry(log_T: usize, layout: &Layout) -> Result<Self, PointsError> {
        if !(1..=usize::from(LOG_T_MAX)).contains(&log_T) {
            return Err(PointsError::Dimension {
                expected: usize::from(LOG_T_MAX),
                actual: log_T,
            });
        }
        use crate::claims::router_short_lane::RouterShortLaneSymbolic;
        use jolt_protocol_traits::expr::SymbolicSumcheck as _;
        Self::new(
            layout,
            vec![F128::zero(); log_T],
            vec![F128::zero(); RouterShortLaneSymbolic::new(()).rounds()],
        )
    }
}
