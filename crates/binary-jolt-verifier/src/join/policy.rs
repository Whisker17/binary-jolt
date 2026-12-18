use super::{
    census::preconditions,
    sealed::{NoEvent, Observer, Sealed},
    ChunkBytes, ChunkProof, CompositionRequest, ExecutionStatement, FlatBytes, JoinError,
    NoObserver,
};
use crate::{
    advice::AdvicePolicy,
    commitment::BitsCommitmentScheme,
    preprocessing::VerifierPreprocessing,
    snapshot::{
        verify_snapshot_opening, SnapshotCertificate, SnapshotCertificateBytes, SnapshotContext,
        SnapshotRequest,
    },
    transcript::Identity,
    verifier::VerifiedChunk,
    whir::merkle::MerkleScratch,
};

/// Owned chunk bytes and decoded certificates for a complete execution.
pub struct FlatDecoded<'a, S: BitsCommitmentScheme> {
    pub preprocessing: &'a VerifierPreprocessing<S>,
    pub execution: &'a ExecutionStatement,
    pub chunks: &'a [ChunkProof],
    pub certificates: &'a [SnapshotCertificate],
    pub policy: AdvicePolicy,
    pub expected_halt_pc: Option<u64>,
}

impl<'a, S: BitsCommitmentScheme> FlatDecoded<'a, S> {
    /// Constructs an execution request that forbids untrusted advice.
    pub fn new(
        preprocessing: &'a VerifierPreprocessing<S>,
        execution: &'a ExecutionStatement,
        chunks: &'a [ChunkProof],
        certificates: &'a [SnapshotCertificate],
    ) -> Self {
        Self {
            preprocessing,
            execution,
            chunks,
            certificates,
            policy: AdvicePolicy::Forbid,
            expected_halt_pc: None,
        }
    }
}

impl<S: BitsCommitmentScheme> CompositionRequest for FlatDecoded<'_, S> {
    type Verified = ();
    type Event<'a> = ();
}

impl<S: BitsCommitmentScheme> Sealed for FlatDecoded<'_, S> {
    type Events = NoEvent;

    fn run(
        self,
        _: impl Observer<Self::Events>,
    ) -> Result<<Self as CompositionRequest>::Verified, JoinError> {
        let Self {
            preprocessing,
            execution,
            chunks,
            certificates,
            policy,
            expected_halt_pc,
        } = self;
        preconditions(execution, chunks.len(), certificates.len())?;
        // The directory must establish chunk order before a cut determines
        // the expected snapshot geometry of its certificate.
        FlatBytes {
            preprocessing,
            execution,
            policy,
            expected_halt_pc,
            expected_advice: None,
            chunks: &chunks
                .iter()
                .map(|chunk| ChunkBytes {
                    statement: &chunk.statement,
                    proof: &chunk.proof,
                })
                .collect::<Vec<_>>(),
            certificates: &certificates
                .iter()
                .map(|cert| cert.opening.as_slice())
                .collect::<Vec<_>>(),
        }
        .verify_package(NoObserver, SnapshotCertificate::check_owned)
    }
}

pub(super) struct CutKey {
    identity: Identity,
    key_digest: [u8; 32],
}

impl CutKey {
    pub(super) fn new<S: BitsCommitmentScheme>(
        preprocessing: &VerifierPreprocessing<S>,
        parameter_set: u8,
    ) -> Self {
        Self {
            identity: Identity::from_preprocessing(preprocessing, parameter_set),
            key_digest: preprocessing.snapshot_key_digest(),
        }
    }

    pub(super) fn verify(
        &self,
        cut: usize,
        left: &VerifiedChunk,
        right: &VerifiedChunk,
        certificate: SnapshotCertificateBytes<'_>,
    ) -> Result<(), JoinError> {
        let request_out = left.request_out().ok_or(JoinError::Seam { cut })?;
        let request_in = right.request_in().ok_or(JoinError::Seam { cut })?;
        let seals = [
            left.seal().ok_or(JoinError::Seam { cut })?,
            right.seal().ok_or(JoinError::Seam { cut })?,
        ];
        self.verify_requests(
            cut,
            request_out,
            request_in,
            &seals,
            certificate,
            &mut MerkleScratch::default(),
        )
    }

    pub(super) fn verify_requests(
        &self,
        cut: usize,
        request_out: &SnapshotRequest,
        request_in: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
        certificate: SnapshotCertificateBytes<'_>,
        scratch: &mut MerkleScratch,
    ) -> Result<(), JoinError> {
        let context = SnapshotContext {
            identity: self.identity,
            key_digest: self.key_digest,
            cut: u32::try_from(cut).map_err(|_| JoinError::Shape)?,
        };
        verify_snapshot_opening(
            &context,
            request_out,
            request_in,
            seals,
            certificate,
            scratch,
        )
        .map_err(|source| JoinError::Certificate { cut, source })
    }
}
