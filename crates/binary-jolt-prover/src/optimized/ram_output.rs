//! Packed final-RAM output checking with an owned device producer.

use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::state::BinaryProofState;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::ram_output::{RamOutputCore, RamOutputError};
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::public::io::word_at;
use binary_jolt_verifier::stages::memory::read::ram_output_check::{
    RamOutputCheck, RamOutputCheckInputClaims, RamOutputCheckOutputClaims,
};
use jolt_field::F128;
use jolt_kernel_algorithms::mem::drop_in_background_thread;
use jolt_kernels::{
    KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use std::sync::Arc;

/// Prepares the device producer or `RamOutputCore` from public mask words.
/// Public I/O comes from the checked statement and is zero outside its mask;
/// `RamOutputCheck::new` enforces this support condition for direct relation construction.
/// Both producers release the final image at `finish_rounds`.
#[derive(Default)]
pub struct RamOutputCheckPrepare;

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct RamOutputKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    core: RamOutputBackend,
}

enum RamOutputBackend {
    Host(Box<RamOutputCore>),
}

impl<D: DigitWord>
    PrepareKernelWithPlane<F128, RamOutputCheck<F128>, BinaryJoltPlane, BinaryProofState<D>>
    for RamOutputCheckPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState<D>,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, RamOutputCheck<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState<D>, Relation = RamOutputCheck<F128>>>,
        KernelError<F128>,
    > {
        let relation = inputs.relation;
        let io = relation.io();
        let host_word = || KernelError::InvariantViolation {
            reason: "admitted RAM mask exceeds the host word",
        };
        let mask = usize::try_from(io.io_mask_start).map_err(|_| host_word())?
            ..usize::try_from(io.io_mask_end).map_err(|_| host_word())?;
        let words = witness.final_ram.len();
        if mask.start > mask.end || mask.end > words {
            return Err(BinaryJoltKernelError::from(RamOutputError::Mask {
                start: mask.start,
                end: mask.end,
                words,
            })
            .into());
        }
        let weights: [F128; 64] =
            eq_table(relation.r_bit(), None)
                .try_into()
                .map_err(|_: Vec<F128>| KernelError::InvariantViolation {
                    reason: "RAM output requires 64 bit weights",
                })?;
        let _ = session;
        let io_words: Vec<_> = tracing::info_span!("ram_output.public_mask")
            .in_scope(|| mask.clone().map(|index| word_at(io, index)).collect());
        let lift = Arc::new(BitLinearMap::new(&weights));
        let core = RamOutputCore::new(
            Arc::clone(witness.final_ram),
            mask,
            &io_words,
            lift,
            relation.tau(),
        )
        .map_err(BinaryJoltKernelError::from)?;
        Ok(Box::new(RamOutputKernel {
            core: RamOutputBackend::Host(Box::new(core)),
        }))
    }
}

impl ProveRounds<F128> for RamOutputKernel {
    fn num_rounds(&self) -> usize {
        match &self.core {
            RamOutputBackend::Host(core) => core.num_rounds(),
        }
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match &mut self.core {
            RamOutputBackend::Host(core) => core.prove_round(bind, round, previous_claim),
        }
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.core {
            RamOutputBackend::Host(core) => core.finish_rounds(bind),
        }
    }
}

impl<D: DigitWord> SumcheckKernel<F128, BinaryProofState<D>> for RamOutputKernel {
    type Relation = RamOutputCheck<F128>;
    fn output_claims(
        &mut self,
        _inputs: &RamOutputCheckInputClaims<F128>,
    ) -> Result<RamOutputCheckOutputClaims<F128>, SumcheckKernelError<F128>> {
        Ok(RamOutputCheckOutputClaims {
            ram_final: match &self.core {
                RamOutputBackend::Host(core) => core.final_value(),
            },
        })
    }
    fn park_residue(self: Box<Self>, _session: &mut BinaryProofState<D>) {
        match self.core {
            RamOutputBackend::Host(core) => drop_in_background_thread(core),
        }
    }
}
