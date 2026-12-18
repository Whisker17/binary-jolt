//! Advice backend dispatch and ownership of the resident genesis oracle.

use jolt_field::F128;
use std::error::Error as StdError;
use std::sync::Arc;

use binary_jolt_arith::ROW_WORDS;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::backend::{
    AdviceCommitmentState, AdviceReductionRequest, ResidentAdviceCommitment,
};
use binary_jolt_prover::prover::{CpuBackend, ProvingBackend};
use binary_jolt_verifier::advice::{reduction::AdviceReductionProof, AdviceIdentity, AdviceRegion};
use binary_jolt_verifier::commitment::BitsOpening;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::transcript::PreparedTranscript;
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};

use crate::backend::{CudaSession, WireOutput};
use crate::device::advice::{AdviceDeviceError, AdviceLayout, ResidentAdviceReduction};
use crate::device::whir::snapshot::FoldedContinuationOracle;
use crate::device::DeviceTable;

#[cfg(test)]
mod tests;

fn device(error: impl StdError + Send + Sync + 'static) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(Box::new(error))
}

struct ResidentAdvice {
    region: AdviceRegion,
    generation: u64,
    oracle: FoldedContinuationOracle,
}

impl ResidentAdvice {
    fn matches(&self, session: &CudaSession<'_>, expected_generation: Option<u64>) -> bool {
        expected_generation.is_none_or(|expected| expected == self.generation)
            && session
                .snapshots
                .is_advice_generation_active(self.generation)
            && session.context.same_context(&self.oracle.rows().ctx)
    }
}

/// Result of binding and committing device-staged genesis advice once on device.
#[expect(
    dead_code,
    reason = "fields consumed by C2/I3 strict resident genesis path"
)]
pub(crate) struct ResidentAdviceCommit {
    pub commitment: ResidentAdviceCommitment,
    pub identity_bytes: usize,
}

impl CudaSession<'_> {
    /// Strict device-resident genesis advice packing and commitment with zero
    /// host packing, zero host replay collection, and zero `CpuBackend` fallback.
    #[cfg_attr(
        any(not(test), feature = "cuda"),
        expect(dead_code, reason = "consumed by C2/I3 strict resident genesis path")
    )]
    pub(crate) fn commit_resident_advice<T: PreparedTranscript>(
        &self,
        region: AdviceRegion,
        generation: u64,
        framed_bytes: &DeviceTable<u64>,
        failure_latch: &DeviceTable<u32>,
        transcript: &mut T,
    ) -> Result<ResidentAdviceCommit, BinaryJoltProverError> {
        if !self.snapshots.can_bind_advice_generation(generation) {
            return Err(device(AdviceDeviceError::Binding));
        }
        let layout = self
            .shape
            .advice_layout()
            .ok_or_else(|| device(AdviceDeviceError::Binding))?;
        let (commitment, oracle, identity_bytes) = layout
            .pack_and_commit_resident(
                &self.context,
                region,
                framed_bytes,
                failure_latch,
                transcript,
            )
            .map_err(device)?;
        let identity =
            AdviceIdentity::new(region, commitment).map_err(BinaryJoltProverError::from)?;
        let advice = ResidentAdvice {
            region,
            generation,
            oracle,
        };
        let bound = ResidentAdviceCommitment::new(
            identity,
            generation,
            AdviceCommitmentState::Device(Box::new(advice)),
        )
        .map_err(BinaryJoltProverError::from)?;
        if !self.snapshots.activate_advice_generation(generation) {
            return Err(device(AdviceDeviceError::Binding));
        }
        Ok(ResidentAdviceCommit {
            commitment: bound,
            identity_bytes,
        })
    }

    /// Strict device-resident advice reduction with device-built factors,
    /// squeezed column evaluation point, verifier masked terminal check, and
    /// zero `CpuBackend` fallback.
    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by C2/I3 strict resident genesis path")
    )]
    pub(crate) fn reduce_resident_advice<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        generation: u64,
        input: ResidentAdviceReduction<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        let AdviceCommitmentState::Device(state) = state else {
            return Err(device(AdviceDeviceError::Binding));
        };
        let advice = state
            .downcast_ref::<ResidentAdvice>()
            .filter(|advice| {
                advice.region == input.region && advice.matches(self, Some(generation))
            })
            .ok_or_else(|| device(AdviceDeviceError::Binding))?;
        let layout = self
            .shape
            .advice_layout()
            .ok_or_else(|| device(AdviceDeviceError::Binding))?;
        layout
            .reduce_resident(&self.context, &advice.oracle, input, transcript)
            .map_err(device)
    }

    /// Strict device-resident advice opening requiring matching active
    /// generation and device context with zero `CpuBackend` fallback.
    #[cfg_attr(
        any(not(test), feature = "cuda", not(feature = "test-utils")),
        expect(dead_code, reason = "consumed by C2/I3 strict resident genesis path")
    )]
    pub(crate) fn open_resident_advice<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        generation: u64,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        let AdviceCommitmentState::Device(state) = state else {
            return Err(device(AdviceDeviceError::Binding));
        };
        let advice = state
            .downcast::<ResidentAdvice>()
            .map_err(|_| device(AdviceDeviceError::Binding))?;
        if !advice.matches(self, Some(generation)) {
            return Err(device(AdviceDeviceError::Binding));
        }
        advice.oracle.open(opening, transcript).map_err(device)
    }

    pub(in crate::backend) fn commit_session_advice<T: PreparedTranscript>(
        &self,
        region: AdviceRegion,
        rows: &Arc<[[u64; ROW_WORDS]]>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, AdviceCommitmentState), BinaryJoltProverError> {
        let Some(layout) = self.shape.advice_layout() else {
            self.allow_host("advice.commit")?;
            return CpuBackend.commit_advice(region, rows, transcript);
        };
        let commit = AdviceLayout::commit::<T>;
        #[cfg(all(test, not(feature = "cuda")))]
        let commit = if crate::device::emulation::calls().is_some() {
            AdviceLayout::commit_model::<T>
        } else {
            commit
        };
        let (commitment, oracle) =
            commit(layout, &self.context, region, rows, transcript).map_err(device)?;
        let generation = self.snapshots.allocate_advice_generation();
        let advice = ResidentAdvice {
            region,
            generation,
            oracle,
        };
        Ok((commitment, AdviceCommitmentState::Device(Box::new(advice))))
    }

    pub(in crate::backend) fn reduce_session_advice<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        let AdviceCommitmentState::Device(state) = state else {
            self.allow_host("advice.reduce")?;
            return CpuBackend.reduce_advice_for_generation(
                state,
                expected_generation,
                request,
                transcript,
            );
        };
        let advice = state
            .downcast_ref::<ResidentAdvice>()
            .filter(|advice| {
                advice.region == request.region && advice.matches(self, expected_generation)
            })
            .ok_or_else(|| device(AdviceDeviceError::Binding))?;
        let layout = self
            .shape
            .advice_layout()
            .ok_or_else(|| device(AdviceDeviceError::Binding))?;
        layout
            .reduce(&self.context, &advice.oracle, request, transcript, None)
            .map_err(device)
    }

    pub(in crate::backend) fn reduce_session_advice_stream<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        let AdviceCommitmentState::Device(state) = state else {
            self.allow_host("advice.reduce")?;
            return CpuBackend.reduce_advice_stream_for_generation(
                state,
                expected_generation,
                request,
                transcript,
                wire,
            );
        };
        let advice = state
            .downcast_ref::<ResidentAdvice>()
            .filter(|advice| {
                advice.region == request.region && advice.matches(self, expected_generation)
            })
            .ok_or_else(|| device(AdviceDeviceError::Binding))?;
        let layout = self
            .shape
            .advice_layout()
            .ok_or_else(|| device(AdviceDeviceError::Binding))?;
        // Emulated launches produce no sumcheck records. Model the reduction
        // after checking the device oracle and its active generation.
        #[cfg(all(test, not(feature = "cuda")))]
        if crate::device::emulation::calls().is_some() && !request.rows.is_empty() {
            return binary_jolt_prover::stages::memory::advice::prove_stream(
                &request.region,
                request.rows,
                request.address,
                request.bit,
                transcript,
                wire,
            )
            .map_err(device);
        }
        layout
            .reduce(
                &self.context,
                &advice.oracle,
                request,
                transcript,
                Some(wire),
            )
            .map(|(proof, claim)| (proof.evaluation, claim))
            .map_err(device)
    }

    pub(in crate::backend) fn open_session_advice<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        let AdviceCommitmentState::Device(state) = state else {
            self.allow_host("advice.open")?;
            return CpuBackend.open_advice_for_generation(
                state,
                expected_generation,
                opening,
                transcript,
            );
        };
        let advice = state
            .downcast::<ResidentAdvice>()
            .map_err(|_| device(AdviceDeviceError::Binding))?;
        if !advice.matches(self, expected_generation) {
            return Err(device(AdviceDeviceError::Binding));
        }
        advice.oracle.open(opening, transcript).map_err(device)
    }

    pub(in crate::backend) fn open_session_advice_stream<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), BinaryJoltProverError> {
        let AdviceCommitmentState::Device(state) = state else {
            self.allow_host("advice.open")?;
            return CpuBackend.open_advice_stream_for_generation(
                state,
                expected_generation,
                opening,
                transcript,
                wire,
            );
        };
        let advice = state
            .downcast::<ResidentAdvice>()
            .map_err(|_| device(AdviceDeviceError::Binding))?;
        if !advice.matches(self, expected_generation) {
            return Err(device(AdviceDeviceError::Binding));
        }
        advice
            .oracle
            .open_stream(opening, transcript, wire)
            .map_err(device)
    }
}
