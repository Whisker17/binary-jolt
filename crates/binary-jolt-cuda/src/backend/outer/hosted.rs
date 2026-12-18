use binary_jolt_prover::recorder::StreamRecorder;
use binary_jolt_prover::stages::hosted::{HostedOutcome, HostedProver, HostedRecorder};
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::stages::spartan::lane::{
    verify::expand, Output, SpartanLaneBatchChallenges, SpartanLaneBatchInputClaims,
    SpartanLaneBatchSumchecks, SpartanOuterOutputClaims,
};
use jolt_field::F128;
use jolt_sumcheck::{prove_batch, SequentialRounds, SumcheckError};
use jolt_transcript::ProverState;

use super::{DeviceOuterProof, OuterError};
use crate::backend::front::setup::{
    AuxOutcomeView, AuxProofRanges, FrontError, OutcomeViews, ReceiptId, SparseOutcomeView,
};
use crate::device::schedule::outer::{FoldedOuter, FoldedOuterRows, NativeRounds};
use crate::device::{PlanError, ProofContext, Shape, TableId, OUTER};

#[derive(Debug)]
pub(super) struct Layout {
    draws: TableId<F128>,
    reply: TableId<F128>,
    rounds: usize,
}

impl Layout {
    pub(super) fn declare(shape: &mut Shape, rounds: usize) -> Result<Self, PlanError> {
        Ok(Self {
            draws: shape.table(rounds + 1, OUTER..=OUTER)?,
            reply: shape.table(4, OUTER..=OUTER)?,
            rounds,
        })
    }

    pub(super) fn fields(&self) -> usize {
        self.rounds + 5
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one shared batch drives the lane and sparse rounds"
    )]
    pub(super) fn prove(
        &self,
        ctx: &ProofContext,
        producer: &FoldedOuter<'_, FoldedOuterRows<'_>>,
        batch: &SpartanLaneBatchSumchecks<F128>,
        challenges: &SpartanLaneBatchChallenges<F128>,
        transcript: &mut ProverState<LaneKeccak>,
        members: Vec<Box<dyn HostedProver>>,
        used_resident: bool,
        out: &mut WireOutput,
    ) -> Result<DeviceOuterProof, OuterError> {
        let mut native = NativeRounds::new(
            ctx,
            producer,
            ctx.reserve(self.draws, self.rounds + 1)?,
            ctx.reserve(self.reply, 4)?,
        )?;
        let inputs = SpartanLaneBatchInputClaims {
            spartan_outer: Default::default(),
        };
        let points = batch.empty_input_points();
        let mut recorder = HostedRecorder::stream(
            StreamRecorder::new(out, "spartan.outer").derived_inputs(),
            members,
        );
        let (head, coefficients) = batch
            .begin_batch(&inputs, challenges, &mut recorder, transcript)
            .map_err(SumcheckError::backend)?;
        recorder.schedule(&head, transcript)?;
        let proved = prove_batch(
            &head,
            &mut [&mut native],
            &mut SequentialRounds,
            &mut recorder,
            transcript,
        )?;
        let wire = native.outputs()?;
        let [az, bz, cz] = wire;
        let values = SpartanOuterOutputClaims { az, bz, cz };
        let claims = expand(&values);
        let outputs = batch
            .derive_opening_points(&proved.challenges, &points)
            .map_err(SumcheckError::backend)?;
        let expected = batch
            .expected_final_claim(
                &head,
                &proved.challenges,
                &coefficients,
                &points,
                &claims,
                &outputs,
                challenges,
            )
            .map_err(SumcheckError::backend)?;
        if expected != proved.final_claim {
            return Err(OuterError::Relation);
        }
        let (recorded, outcomes) = recorder.finish_hosted(&wire, None, transcript)?;
        Ok(DeviceOuterProof {
            proof: (
                BatchProof {
                    rounds: recorded.proof,
                    values,
                },
                Output {
                    claims,
                    points: outputs,
                },
            ),
            used_resident,
            outcomes,
        })
    }
}

/// Ordered outer hosted-member adapter for the resident front: queues sparse prologue
/// members first and optional auxiliary reduction last, consumes decoder and
/// record borrows at the final member read, and builds [`OutcomeViews`] for
/// [`ResidentFront::finish_outer`](crate::backend::front::setup::ResidentFront::finish_outer).
#[derive(Clone, Debug)]
pub(crate) struct ResidentOuterAdapter {
    prologue_members: usize,
    expect_auxiliary: bool,
    aux_proof_ranges: Option<AuxProofRanges>,
    decoder_consumed: bool,
    records_consumed: bool,
}

#[cfg_attr(
    not(all(test, feature = "test-utils")),
    expect(dead_code, reason = "I3 resident outer adapter is activated by I4")
)]
impl ResidentOuterAdapter {
    pub(crate) fn new(
        prologue_members: usize,
        aux_proof_ranges: Option<AuxProofRanges>,
    ) -> Result<Self, FrontError> {
        let expect_auxiliary = aux_proof_ranges.is_some();
        Ok(Self {
            prologue_members,
            expect_auxiliary,
            aux_proof_ranges,
            decoder_consumed: false,
            records_consumed: false,
        })
    }

    pub(crate) fn expected_total_members(&self) -> usize {
        self.prologue_members + usize::from(self.expect_auxiliary)
    }

    /// Marks the decoder and record member borrows consumed at the last member read.
    pub(crate) fn consume_borrows(&mut self) -> Result<(), FrontError> {
        if self.decoder_consumed || self.records_consumed {
            return Err(FrontError::AlreadyResolved);
        }
        self.decoder_consumed = true;
        self.records_consumed = true;
        Ok(())
    }

    /// Splits ordered outer hosted outcomes (`sparse[..prologue_members]` then
    /// optional trailing `auxiliary`) into [`OutcomeViews`].
    pub(crate) fn into_outcomes(
        self,
        outcomes: &[HostedOutcome],
        outer_receipt: ReceiptId,
    ) -> Result<OutcomeViews, FrontError> {
        let pairs: Vec<(Vec<F128>, Vec<F128>)> = outcomes
            .iter()
            .map(|outcome| (outcome.point.clone(), outcome.output_claims.clone()))
            .collect();
        self.into_point_claims(&pairs, outer_receipt)
    }

    /// Splits ordered `(point, output_claims)` pairs from resident outer
    /// execution (`sparse[..prologue_members]` then optional trailing
    /// `auxiliary`) into [`OutcomeViews`] without constructing host
    /// `Box<dyn HostedProver>` wrappers.
    pub(crate) fn into_point_claims(
        self,
        outcomes: &[(Vec<F128>, Vec<F128>)],
        outer_receipt: ReceiptId,
    ) -> Result<OutcomeViews, FrontError> {
        if outcomes.len() != self.expected_total_members() {
            return Err(FrontError::OuterOutcomeCount);
        }
        let (sparse_slice, aux_slice) = outcomes.split_at(self.prologue_members);
        let sparse = sparse_slice
            .iter()
            .map(|(point, output_claims)| SparseOutcomeView {
                point: point.clone(),
                output_claims: output_claims.clone(),
            })
            .collect();
        let auxiliary = match (self.aux_proof_ranges, aux_slice) {
            (None, []) => Vec::new(),
            (Some(proof_ranges), [(point, output_claims)]) => vec![AuxOutcomeView {
                point: point.clone(),
                output_claims: output_claims.clone(),
                proof_ranges,
            }],
            _ => return Err(FrontError::AuxStateMismatch),
        };
        Ok(OutcomeViews {
            prologue_members: self.prologue_members,
            sparse,
            auxiliary,
            outer_receipt,
            decoder_consumed: self.decoder_consumed,
            records_consumed: self.records_consumed,
        })
    }
}
