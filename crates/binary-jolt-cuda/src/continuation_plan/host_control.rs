//! Advised RV64IM cuts with host control and device commitments.

use std::error::Error;

use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::{
    admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK,
    advice::AdviceRegion,
    commitment::BitsCommitmentScheme,
    statement::{CheckedInputs, FamilyDescriptor},
    whir::{params::ParameterSet, WhirBits},
};

use super::{native_records, trace_commits, AdvisedCut, AdvisedWhirSession, SNAPSHOT_SLOTS};
use crate::{
    capability::program_port_capability, device::whir, fits, CapabilityMiss, ContinuationPlanError,
    CudaBackend, GpuError, Shape,
};

/// Only WHIR, genesis advice and snapshot operations use this arena. The host
/// proves the configuration-specific batches, including Zicclsm control.
pub struct AdvisedWhirPlan {
    shape: Shape,
    program: [u8; 32],
    cuts: Vec<FamilyDescriptor>,
    pub arena_bytes: u64,
    pub snapshot_log_words: Option<u8>,
}

impl AdvisedWhirPlan {
    pub fn new(
        log_t: u8,
        preprocessing: &ProverPreprocessing<WhirBits>,
        advice: AdviceRegion,
        cuts: &[AdvisedCut],
    ) -> Result<Self, Box<dyn Error>> {
        let verifier = preprocessing.verifier();
        let configuration = preprocessing.bytecode().configuration();
        if configuration != RV64IM_ZICCLSM_XKECCAK {
            return Err(CapabilityMiss::Configuration { configuration }.into());
        }
        program_port_capability(preprocessing.bytecode())?;
        let key = verifier.key().ok_or(CapabilityMiss::Continuation)?;
        let row = verifier
            .admission()
            .continuation_advice_row(configuration)
            .ok_or(CapabilityMiss::Continuation)?;
        if key.descriptor_digest() != row.digest() {
            return Err(CapabilityMiss::Continuation.into());
        }
        let max_rows = cuts
            .iter()
            .map(AdvisedCut::log_rows)
            .max()
            .ok_or(ContinuationPlanError::NoCuts)?;
        for (index, cut) in cuts.iter().enumerate() {
            if !native_records(&cut.families) {
                return Err(CapabilityMiss::ZicclsmControl { configuration }.into());
            }
            if cut.families.layout().configuration() != configuration
                || cut.families.log_T() != usize::from(log_t)
                || cut.families.registration_digest() != Some(key.descriptor_digest())
                || cut.families.layout().log_K_bytecode()
                    != key.metadata().geometry.log_K_bytecode()
                || cut.snapshot.is_some() != (index + 1 < cuts.len())
            {
                return Err(ContinuationPlanError::CutGeometry { index }.into());
            }
        }
        let commits = trace_commits(
            cuts,
            key.metadata().geometry,
            ParameterSet::default(),
            verifier.hash_suite(),
        )?;
        let sheet_bits = max_rows
            .checked_sub(usize::from(log_t))
            .ok_or(CapabilityMiss::Continuation)?;
        let sheets = 1_u32
            .checked_shl(u32::try_from(sheet_bits)?)
            .ok_or(CapabilityMiss::Continuation)?;
        let mut shape = Shape::new(u32::from(log_t), sheets, Vec::new());
        shape.commit_shapes(&commits)?;
        shape.continuation_advice(advice)?;
        let snapshot_log_words = cuts.iter().filter_map(|cut| cut.snapshot).max();
        if let Some(words) = snapshot_log_words {
            shape.continuation_snapshots(words, SNAPSHOT_SLOTS)?;
        }
        let arena = fits(&shape)?;
        if commits.iter().any(|commit| !whir::admits(&arena, commit)) {
            return Err(CapabilityMiss::Continuation.into());
        }
        Ok(Self {
            shape,
            program: *verifier.program().binding_digest(),
            cuts: cuts.iter().map(|cut| cut.families.clone()).collect(),
            arena_bytes: arena.bytes(),
            snapshot_log_words,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn session<'a>(
        &'a self,
        backend: &'a CudaBackend,
    ) -> Result<AdvisedWhirSession<'a>, GpuError> {
        Ok(AdvisedWhirSession::new(self, backend.session(&self.shape)?))
    }

    pub(crate) fn check_cut<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
    ) -> Result<(), CapabilityMiss> {
        let index = checked
            .continuation()
            .map_or(0, |header| header.index() as usize);
        if checked.preprocessing().program().binding_digest() != &self.program
            || checked.role().has_input() != (index != 0)
            || checked.role().has_output() != (index + 1 < self.cuts.len())
            || self.cuts.get(index) != Some(checked.families())
        {
            return Err(CapabilityMiss::Continuation);
        }
        Ok(())
    }
}
