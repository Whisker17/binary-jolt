//! The auxiliary source prover (`docs/book/src/protocol/bitz.md`, "Multi-level BitZ with parity
//! CRT"). Each entry point mirrors its verifier owner in `binary_jolt_verifier::bitz::auxiliary`
//! and reuses its descriptor, checks and codec:
//! - [`commit`]: the descriptor and the root's WHIR commit session, before the exponent
//!   prover binds the terminal partials. A one-level schedule has no root; the caller skips it.
//! - [`AuxProverCommitted::member`]: the batched linear reduction to one root claim.
//! - [`open`]: the root's own opening.

pub mod reduce;

use crate::stages::hosted::HostedProver;
use binary_jolt_pcs::{
    commit::{commit_with_parameters, ProverState},
    open::{open as open_whir, open_stream as open_whir_stream},
};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::{
    bitz::{
        auxiliary::{AuxError, AuxSource},
        leaves::AuxiliaryEndpoint,
    },
    commitment::BitsWire,
    points::PointsError,
    stages::reduce::cycles::columns::ColumnsClaim,
    transcript::{PayloadError, PreparedTranscript},
    whir::{error::WhirError, wire::WhirOpeningProof},
};
use jolt_field::F128;
use jolt_transcript::{FieldTranscript, VerificationError};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AuxProveError {
    #[error(transparent)]
    Aux(#[from] AuxError),
    #[error(transparent)]
    Whir(#[from] WhirError),
    #[error(transparent)]
    Points(#[from] PointsError),
    #[error(transparent)]
    Payload(#[from] PayloadError),
    #[error(transparent)]
    Transcript(#[from] VerificationError),
    #[error("expected {expected} auxiliary rows, got {got}")]
    Rows { expected: usize, got: usize },
    #[error("the auxiliary row count does not fit this platform")]
    Geometry,
}

/// The committed root: its plan, its rows and the WHIR state its opening consumes.
pub struct AuxProverCommitted {
    source: AuxSource,
    rows: Arc<[[u64; 4]]>,
    state: ProverState,
}

impl AuxProverCommitted {
    pub fn member<T: FieldTranscript<F128>>(
        &self,
        claims: &[AuxiliaryEndpoint],
        transcript: &mut T,
    ) -> Result<Box<dyn HostedProver>, AuxProveError> {
        member_for_rows(&self.source, Arc::clone(&self.rows), claims, transcript)
    }

    pub fn into_pending(self, claim: ColumnsClaim) -> AuxProverPending {
        AuxProverPending {
            state: self.state,
            claim,
        }
    }
}

fn check_rows(source: &AuxSource, got: usize) -> Result<(), AuxProveError> {
    let log_rows =
        u32::try_from(source.geometry().log_rows).map_err(|_| AuxProveError::Geometry)?;
    let expected = 1usize
        .checked_shl(log_rows)
        .ok_or(AuxProveError::Geometry)?;
    if got != expected {
        return Err(AuxProveError::Rows { expected, got });
    }
    Ok(())
}

/// Builds the outer member from the packed rows of a CPU or device commitment.
pub fn member_for_rows<T: FieldTranscript<F128>>(
    source: &AuxSource,
    rows: Arc<[[u64; 4]]>,
    claims: &[AuxiliaryEndpoint],
    transcript: &mut T,
) -> Result<Box<dyn HostedProver>, AuxProveError> {
    check_rows(source, rows.len())?;
    Ok(Box::new(reduce::member(source, rows, claims, transcript)?))
}

/// The root's claim after the batched reduction, waiting for its opening.
pub struct AuxProverPending {
    state: ProverState,
    claim: ColumnsClaim,
}

impl AuxProverPending {
    pub fn claim(&self) -> &ColumnsClaim {
        &self.claim
    }
}

/// Binds the descriptor and commits the completed auxiliary rows. The partial
/// store initializes unused words to zero; the protocol does not constrain that tail.
pub fn commit<T: FieldTranscript<F128>>(
    source: AuxSource,
    rows: Arc<[[u64; 4]]>,
    transcript: &mut T,
) -> Result<(Vec<u8>, AuxProverCommitted), AuxProveError> {
    check_rows(&source, rows.len())?;
    let geometry = source.geometry();
    let (commitment, state) = commit_with_parameters(
        geometry,
        source.parameters(),
        AuxSource::OPENING,
        &rows,
        transcript,
    )?;
    let mut bytes = Vec::new();
    commitment.write(&mut bytes);
    Ok((
        bytes,
        AuxProverCommitted {
            source,
            rows,
            state,
        },
    ))
}

pub fn open_stream<T: PreparedTranscript>(
    pending: AuxProverPending,
    transcript: &mut T,
    wire: &mut Output,
) -> Result<(), AuxProveError> {
    open_stream_with(transcript, wire, |transcript, wire| {
        Ok(open_whir_stream(
            pending.state,
            &pending.claim.opening(),
            transcript,
            wire,
        )?)
    })
}

pub(crate) fn open_stream_with<T: PreparedTranscript, E>(
    transcript: &mut T,
    wire: &mut Output,
    open_root: impl FnOnce(&mut T, &mut Output) -> Result<(), E>,
) -> Result<(), E> {
    open_root(transcript, wire)
}

/// The root's opening at its reduction claim. Returns the opening bytes.
pub fn open<T: PreparedTranscript>(
    pending: AuxProverPending,
    transcript: &mut T,
) -> Result<Vec<u8>, AuxProveError> {
    open_with(transcript, |transcript| {
        open_whir(pending.state, &pending.claim.opening(), transcript).map_err(AuxProveError::from)
    })
}

/// Encodes the root opening.
pub fn open_with<T: PreparedTranscript, E>(
    transcript: &mut T,
    open_root: impl FnOnce(&mut T) -> Result<WhirOpeningProof, E>,
) -> Result<Vec<u8>, E> {
    let proof = open_root(transcript)?;
    let mut bytes = Vec::new();
    proof.write_for(&mut bytes, AuxSource::OPENING);
    Ok(bytes)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "checked allocation contract fixtures")]
mod tests {
    use super::{commit, AuxProveError};
    use binary_jolt_verifier::{
        bitz::{
            auxiliary::AuxSource,
            plan::{AuxRoot, BitzVersion, Levels},
        },
        transcript::recorded_fixture,
    };
    use std::sync::Arc;

    #[test]
    fn commitment_shares_completed_rows_and_rejects_shape_before_absorption() {
        let levels = Levels::checked(9, &[8, 8], &BitzVersion::DEFAULT).unwrap();
        let root = AuxRoot::planned(&levels, &BitzVersion::DEFAULT).unwrap();
        let source = AuxSource::new(&levels, root.as_ref()).unwrap().unwrap();
        let count = 1usize << source.geometry().log_rows;
        let mut transcript = recorded_fixture(b"auxiliary-shared-rows");
        let events = transcript.events().to_vec();
        let short: Arc<[[u64; 4]]> = vec![[0; 4]; count - 1].into();
        assert!(matches!(
            commit(source.clone(), short, &mut transcript),
            Err(AuxProveError::Rows { .. })
        ));
        assert_eq!(transcript.events(), events);

        let rows: Arc<[[u64; 4]]> = vec![[0xa5; 4]; count].into();
        let (_, committed) = commit(source, Arc::clone(&rows), &mut transcript).unwrap();
        assert!(Arc::ptr_eq(&rows, &committed.rows));
    }
}
