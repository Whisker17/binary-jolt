use binary_jolt_arith::{Configuration, TraceExponent};
#[cfg(feature = "test-utils")]
use binary_jolt_prover::continuation::capacity::CapacityRule;
use binary_jolt_prover::{
    continuation::{
        AssembledChunk, ChunkBuilder, ChunkSealer, DeclarationRule, OverlappedStream, PlannedChunk,
        RunProfile, StreamChunk,
    },
    prover::{ProverPreprocessing, ProvingBackend},
};
use binary_jolt_verifier::{
    advice::CheckedAdvisedExecution,
    join::ChunkProof,
    statement::Statement,
    verifier::VerifiedChunk,
    whir::{params::ParameterSet, WhirBits},
};
use common::jolt_device::MemoryConfig;
use std::time::Duration;

use crate::{
    guest::{fixture::FixtureExecution, AcceptedChunk},
    PipelineResult,
};

use super::StreamResult;

/// Select RAM automatically, pin the whole run, or reproduce a heterogeneous schedule.
#[derive(Clone, Copy, Debug, Default)]
pub enum RamPlan<'a> {
    #[default]
    Automatic,
    Pinned(u8),
    PerChunk(&'a [u8]),
}

impl<'a> RamPlan<'a> {
    pub(super) fn builder(
        self,
        preprocessing: &'a ProverPreprocessing<WhirBits>,
        genesis: &'a Statement,
        log_T: u8,
        parameters: &'a ParameterSet,
    ) -> StreamResult<ChunkBuilder<'a, WhirBits>> {
        let schedule = match self {
            Self::PerChunk(pins) => Some(pins),
            Self::Automatic | Self::Pinned(_) => None,
        };
        let builder = ChunkBuilder::new(
            preprocessing,
            genesis,
            TraceExponent::try_from(u64::from(log_T))?,
            schedule,
            parameters,
        )?;
        Ok(match self {
            Self::Pinned(exponent) => builder.with_ram_exponent(exponent)?,
            _ => builder,
        })
    }
}

pub(crate) fn advised_block_memory(mut memory: MemoryConfig) -> MemoryConfig {
    if memory.max_untrusted_advice_size == 0 {
        memory.max_untrusted_advice_size = std::mem::take(&mut memory.max_input_size);
    }
    memory
}

pub(crate) struct ChunkPublication<'a> {
    pub(crate) configuration: Configuration,
    pub(crate) key: &'a [u8],
    pub(crate) genesis: &'a Statement,
    pub(crate) advice: &'a CheckedAdvisedExecution,
    pub(crate) chunks: &'a mut [AcceptedChunk],
    pub(crate) proofs: &'a [ChunkProof],
    pub(crate) last: bool,
    pub(crate) cpu_prove_seconds: Option<f64>,
    pub(crate) timing: BlockChunkTiming,
}

impl ChunkPublication<'_> {
    pub(crate) fn proof(&self, index: usize) -> PipelineResult<&[u8]> {
        Ok(self
            .proofs
            .get(index)
            .ok_or("missing chunk proof")?
            .proof
            .as_slice())
    }

    pub(crate) fn statement(&self, index: usize) -> PipelineResult<&Statement> {
        Ok(&self
            .proofs
            .get(index)
            .ok_or("missing chunk statement")?
            .statement)
    }

    pub(crate) fn certificate(&self, index: usize) -> PipelineResult<Option<&[u8]>> {
        Ok(self
            .chunks
            .get(index)
            .ok_or("missing accepted chunk")?
            .certificate
            .as_deref())
    }

    pub(crate) fn receipt(&self, index: usize) -> PipelineResult<&VerifiedChunk> {
        self.chunks
            .get(index)
            .ok_or("missing accepted chunk")?
            .receipt()
    }

    /// Drops the serialized seam certificate for `index` and any verification
    /// receipt that no subsequent chunk can consume.
    pub(crate) fn release_chunk(&mut self, index: usize) {
        let is_final_chunk = self.last && index + 1 == self.chunks.len();
        if let Some(chunk) = self.chunks.get_mut(index) {
            chunk.certificate = None;
            if is_final_chunk {
                chunk.receipt = None;
            }
        }
        if let Some(previous) = index
            .checked_sub(1)
            .and_then(|prior| self.chunks.get_mut(prior))
        {
            previous.receipt = None;
        }
    }
}

/// Wall times for sealing, worker wait, wire handling, and verification of one block chunk.
#[derive(Clone, Copy, Debug)]
pub struct BlockChunkTiming {
    pub index: usize,
    pub last: bool,
    pub prove: Duration,
    pub wire: Duration,
    pub verify: Duration,
    pub certificate_wire: Option<Duration>,
    pub certificate_wait: Option<Duration>,
}

/// Canonical wire bytes published with a verified chunk receipt.
pub struct BlockChunkWire<'a> {
    pub proof: &'a [u8],
    /// The incoming seam certificate, if the chunk has a predecessor.
    pub certificate: Option<&'a [u8]>,
}

pub(crate) enum StreamEvent<'a> {
    Chunk(ChunkPublication<'a>),
    Released,
}

/// One cutting profile and the rule for declaring each admitted chunk.
pub struct ChunkProfile {
    pub run: RunProfile,
    pub declaration: DeclarationRule,
    #[cfg(feature = "test-utils")]
    pub trial: CapacityRule,
}

pub(crate) enum StreamPurpose<'a> {
    Flat(Option<&'a mut FixtureExecution>),
    Recursive,
    Profiled(&'a ChunkProfile),
}

pub(super) trait CutPlanner: Sync {
    type Plan: Send;
    const BUFFERED_CUTS: usize = 0;

    fn prepare(&self, _plan: &Self::Plan, _chunk: &AssembledChunk) {}

    fn plan(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        genesis: &Statement,
        cut: &PlannedChunk,
    ) -> StreamResult<Self::Plan>;

    fn plan_and_assemble(
        &self,
        preprocessing: &ProverPreprocessing<WhirBits>,
        genesis: &Statement,
        cut: PlannedChunk,
        assemble: impl FnOnce(PlannedChunk) -> StreamResult<AssembledChunk>,
    ) -> StreamResult<(Self::Plan, AssembledChunk)> {
        let plan = self.plan(preprocessing, genesis, &cut)?;
        let witness = assemble(cut)?;
        Ok((plan, witness))
    }

    fn push(
        &self,
        plan: Self::Plan,
        preprocessing: &ProverPreprocessing<WhirBits>,
        stream: &mut OverlappedStream,
        sealer: &mut ChunkSealer<'_, WhirBits, impl ProvingBackend>,
        witness: AssembledChunk,
    ) -> StreamResult<Option<StreamChunk>>;
}

pub(super) struct Fixed;

impl CutPlanner for Fixed {
    type Plan = ();

    fn plan(
        &self,
        _: &ProverPreprocessing<WhirBits>,
        _: &Statement,
        _: &PlannedChunk,
    ) -> StreamResult<()> {
        Ok(())
    }

    fn push(
        &self,
        (): (),
        _: &ProverPreprocessing<WhirBits>,
        stream: &mut OverlappedStream,
        sealer: &mut ChunkSealer<'_, WhirBits, impl ProvingBackend>,
        witness: AssembledChunk,
    ) -> StreamResult<Option<StreamChunk>> {
        Ok(stream.push(sealer, witness)?)
    }
}
