//! Proof publication for a continuation stream.

use super::{
    handoff, AssembledChunk, CertificateWorker, ChunkSealer, ChunkingError, PendingChunk,
    ProvenChunk,
};
use crate::commitment::BitsCommitmentProver;
use crate::prover::ProvingBackend;
use binary_jolt_verifier::{
    advice::CheckedAdvisedExecution,
    commitment::BitsCommitmentScheme,
    continuation::Continuation,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    snapshot::SnapshotCertificate,
    verifier::{verify, Chunk, VerifiedChunk, VerifyRequest},
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CpuStreamError {
    #[error(transparent)]
    Chunk(#[from] ChunkingError),
    #[error("CPU proof retirement failed: {0}")]
    Retirement(&'static str),
}

impl<S: BitsCommitmentProver, B: ProvingBackend> ChunkSealer<'_, S, B> {
    /// Seals a chunk and drains host CPU retirement before the next proof.
    pub fn prove_cpu_stream(
        &mut self,
        chunk: AssembledChunk,
    ) -> Result<ProvenChunk, CpuStreamError> {
        let proof = self
            .prove_assembled(chunk, None)
            .and_then(PendingChunk::finish);
        tracing::info_span!("continuation.retire")
            .in_scope(handoff::retire_cpu)
            .map_err(CpuStreamError::Retirement)?;
        Ok(proof?)
    }

    /// Seals the next chunk while overlapping its incoming certificate on
    /// `worker`, cancelling and draining the worker on any sealing error.
    pub fn prove_overlapped(
        &mut self,
        chunk: AssembledChunk,
        worker: &mut CertificateWorker,
    ) -> Result<PendingChunk, ChunkingError> {
        match self.prove_assembled(chunk, Some(worker)) {
            Ok(pending) => Ok(pending),
            Err(error) => {
                self.close();
                worker.cancel_and_drain();
                Err(error)
            }
        }
    }
}

/// Ordered async publication pipeline overlapping at most one pending
/// certificate worker completion with the next cut's sealing.
pub struct AsyncStreamPipeline {
    pending: Option<PendingChunk>,
    next_index: u32,
}

impl Default for AsyncStreamPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncStreamPipeline {
    pub fn new() -> Self {
        Self {
            pending: None,
            next_index: 0,
        }
    }

    /// Queues `next` in cut order and finishes the preceding pending chunk so
    /// the worker overlaps with the current cut. Cancels and drains `worker`
    /// on any order or certificate failure.
    pub fn advance(
        &mut self,
        next: PendingChunk,
        worker: &mut CertificateWorker,
    ) -> Result<Option<ProvenChunk>, ChunkingError> {
        let cut = next
            .chunk
            .statement
            .continuation
            .as_ref()
            .map_or(0, Continuation::index);
        if cut != self.next_index {
            self.pending = None;
            worker.cancel_and_drain();
            return Err(ChunkingError::Dimension);
        }
        self.next_index += 1;
        let previous = self.pending.replace(next);
        match previous {
            None => Ok(None),
            Some(previous) => match previous.finish() {
                Ok(proven) => Ok(Some(proven)),
                Err(error) => {
                    self.pending = None;
                    worker.cancel_and_drain();
                    Err(error)
                }
            },
        }
    }

    /// Finishes the final pending chunk and drains on failure.
    pub fn drain(
        mut self,
        worker: &mut CertificateWorker,
    ) -> Result<Option<ProvenChunk>, ChunkingError> {
        match self.pending.take() {
            None => Ok(None),
            Some(last) => match last.finish() {
                Ok(proven) => Ok(Some(proven)),
                Err(error) => {
                    worker.cancel_and_drain();
                    Err(error)
                }
            },
        }
    }
}

/// Serialized certificate bytes and the certificate recovered from those bytes.
pub struct CertificateWire {
    pub bytes: Vec<u8>,
    pub decoded: SnapshotCertificate,
}

impl ProvenChunk {
    /// Checks the current proof against its statement to recover a seam receipt.
    pub fn verify_receipt<S: BitsCommitmentScheme>(
        &self,
        verifier: &VerifierPreprocessing<S>,
        advice: Option<&CheckedAdvisedExecution>,
    ) -> Result<VerifiedChunk, BinaryJoltVerifierError> {
        let chunk = &self.chunk;
        verify(VerifyRequest::chunk_bytes(
            verifier,
            &chunk.statement,
            &chunk.proof,
            Chunk(advice),
        ))
    }

    /// Consumes the incoming certificate and checks its codec at the statement's snapshot size.
    pub fn take_certificate_wire(&mut self) -> Result<Option<CertificateWire>, ChunkingError> {
        self.take_encoded_certificate()?
            .map(|(n, bytes)| {
                let decoded = SnapshotCertificate::from_bytes(n, &bytes)?;
                Ok(CertificateWire { bytes, decoded })
            })
            .transpose()
    }

    fn take_encoded_certificate(&mut self) -> Result<Option<(u8, Vec<u8>)>, ChunkingError> {
        self.certificate
            .take()
            .map(|certificate| {
                let n = self
                    .chunk
                    .statement
                    .continuation
                    .as_ref()
                    .and_then(Continuation::snapshot_in)
                    .ok_or(ChunkingError::Dimension)?
                    .n();
                Ok((n, certificate.to_bytes(n)?))
            })
            .transpose()
    }
}
