//! Ordered verification of all nine reduction batches and the trace and static openings.
pub mod bigint;
#[cfg(all(target_os = "zkvm", feature = "test-utils"))]
mod census;
mod commitments;
pub use commitments::stream::{read_router, RouterSession};
mod entry;
#[cfg(not(target_os = "zkvm"))]
pub use entry::{check_packed_child, check_packed_child_with_header};
mod lanes;
pub use lanes::CycleSession;
mod memory;
mod openings;
mod outer;
pub use outer::verify_outer_stream;
mod reduce;
#[cfg(all(feature = "observe-openings", not(target_os = "zkvm")))]
pub use entry::{observe_openings, ObservedProof};
#[cfg(any(test, feature = "test-utils"))]
pub use entry::{replay_bytes, replay_chunk_bytes};
pub use entry::{
    verify, ByteAdmission, Bytes, Chunk, ChunkReceipt, PinnedChunkBytes, ProofSource,
    RequiredSingle, Role, Single, Staged, VerifiedChunk, VerifyRequest,
};
mod sheet_fold;
#[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
use crate::node_row_profile::{RowPhase, Span};
use crate::{
    advice::CheckedAdvisedExecution,
    commitment::BitsCommitmentScheme,
    error::BinaryJoltVerifierError,
    proof::{ExecutionStream, Header},
    statement::CheckedInputs,
    transcript::SessionTranscript,
    whir::merkle::MerkleScratch,
};
#[cfg(all(test, feature = "test-utils"))]
pub(crate) use commitments::fixture_trace_commitment;
#[cfg(not(target_os = "zkvm"))]
pub use commitments::record_stream_prime;
pub use sheet_fold::SheetFold;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests evaluate and perturb small concrete tables"
)]
mod tests;

pub(crate) fn verify_stream<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    header: &Header<'_>,
    common: Option<&CheckedAdvisedExecution>,
    scratch: &mut MerkleScratch,
) -> Result<(T, VerifiedChunk), BinaryJoltVerifierError> {
    verify_body(checked, header.execution_stream(), common, scratch)
}

fn verify_body<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    body: ExecutionStream<'_, '_>,
    common: Option<&CheckedAdvisedExecution>,
    scratch: &mut MerkleScratch,
) -> Result<(T, VerifiedChunk), BinaryJoltVerifierError> {
    #[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
    let _phase = Span::enter(RowPhase::SumcheckGkr);
    let geometry = checked.keccak_link_geometry()?;
    let advice = body.advice;
    let mut router = commitments::stream::read_body::<S, T>(checked, body, common, &geometry)?;
    record!(stage("router.cycles"));
    let cycles = router.read_cycles(checked);
    record!(sync(&router.channel.transcript));
    let cycles = cycles?;
    record!(stage("memory.read"));
    let result = memory::stream::verify(checked, advice, &mut router, &cycles);
    record!(sync(&router.channel.transcript));
    let (memory, integer) = result?;
    openings::verify_stream(checked, router, cycles, memory, integer, scratch)
}
