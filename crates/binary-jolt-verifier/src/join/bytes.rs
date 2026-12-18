//! Two-pass component verification over immutable borrowed proof slices.

use std::time::{Duration, Instant};

use super::{
    census::{
        advised_execution, check_halt, chunk_error, package_row, preconditions, ChunkHeader,
        DirectoryCensus,
    },
    policy::CutKey,
    sealed::{BytesEvent, Observer, Sealed},
    CompositionRequest, ExecutionStatement, JoinError,
};
use crate::{
    admission::descriptor::admission::check_row_digest,
    advice::{AdviceError, AdviceIdentity, AdvicePolicy, CensusAdvice, CheckedAdvisedExecution},
    commitment::BitsCommitmentScheme,
    error::ProofDecodeError,
    format::{FormatError, ProofKind},
    preprocessing::VerifierPreprocessing,
    proof::{admit, check_kind, read_header, Header, StreamAdmission},
    snapshot::{SnapshotCertificate, SnapshotCertificateBytes, SnapshotError},
    statement::Statement,
    transcript::BinaryJoltVerifierTranscript,
    verifier::verify_stream,
    verifier::VerifiedChunk,
    whir::merkle::MerkleScratch,
};

/// Public endpoints and one immutable encoded component.
pub struct ChunkBytes<'a> {
    pub statement: &'a Statement,
    pub proof: &'a [u8],
}

/// A component that passed the second verification pass.
#[derive(Clone, Copy)]
pub enum VerifiedJoinEvent<'a> {
    Chunk {
        index: usize,
        duration: Duration,
        log_ram: u8,
        previous: Option<(&'a VerifiedChunk, u8)>,
        advice: Option<&'a CheckedAdvisedExecution>,
    },
    Seam {
        cut: usize,
        duration: Duration,
    },
}

/// An encoded execution package. The verifier checks every header and scheduled
/// section bound before decoding proof and certificate bodies. The scheme must
/// support nonallocating backend resource bounds.
pub struct FlatBytes<'a, S: BitsCommitmentScheme> {
    pub preprocessing: &'a VerifierPreprocessing<S>,
    pub execution: &'a ExecutionStatement,
    pub chunks: &'a [ChunkBytes<'a>],
    pub certificates: &'a [&'a [u8]],
    pub policy: AdvicePolicy,
    pub expected_advice: Option<&'a AdviceIdentity>,
    pub expected_halt_pc: Option<u64>,
}

impl<S: BitsCommitmentScheme> CompositionRequest for FlatBytes<'_, S> {
    type Verified = ();
    type Event<'a> = VerifiedJoinEvent<'a>;
}

impl<S: BitsCommitmentScheme> Sealed for FlatBytes<'_, S> {
    type Events = BytesEvent;

    fn run(
        self,
        observe: impl Observer<Self::Events>,
    ) -> Result<<Self as CompositionRequest>::Verified, JoinError> {
        self.verify_package(observe, SnapshotCertificate::check_bytes)
    }
}

impl<S: BitsCommitmentScheme> FlatBytes<'_, S> {
    pub(super) fn verify_package(
        self,
        mut observe: impl Observer<BytesEvent>,
        check_certificate: impl Fn(u8, &[u8]) -> Result<u64, SnapshotError>,
    ) -> Result<(), JoinError> {
        let Self {
            preprocessing,
            execution,
            chunks,
            certificates,
            policy,
            expected_advice,
            expected_halt_pc,
        } = self;
        preconditions(execution, chunks.len(), certificates.len())?;
        check_prefixes(preprocessing, chunks, policy, execution.n_max)?;
        let total_bytes = chunks
            .iter()
            .map(|chunk| chunk.proof)
            .chain(certificates.iter().copied())
            .try_fold(0_u64, |sum, bytes| {
                sum.checked_add(u64::try_from(bytes.len()).map_err(|_| JoinError::Shape)?)
                    .ok_or(JoinError::Shape)
            })?;
        let first_chunk = chunks.first().ok_or(JoinError::Shape)?;
        let pending = |index: usize| {
            let chunk = chunks.get(index).ok_or(JoinError::Shape)?;
            read_header(
                chunk.proof,
                preprocessing,
                chunk.statement,
                policy,
                None,
                StreamAdmission::Inspect,
            )
            .map_err(|error| chunk_error(index, error))
        };
        let first = pending(0)?;
        let first_header = chunk_header(first_chunk.statement, &first);
        let row = package_row(
            preprocessing,
            first_chunk.statement,
            first.advice().is_some(),
            Some(first.log_T()),
            execution.n_max,
            0,
        )?;
        let row = row.as_ref();
        let mut census =
            DirectoryCensus::new(preprocessing, execution, chunks.len(), first_header, policy);
        census.scan(preprocessing, 0, first_header, row);
        let mut final_pc = first.final_pc();
        for (index, chunk) in chunks.iter().enumerate().skip(1) {
            let header = pending(index)?;
            census.scan(
                preprocessing,
                index,
                chunk_header(chunk.statement, &header),
                row,
            );
            final_pc = header.final_pc();
        }
        census.finish()?;
        let parameter_set = first.parameter_set();
        let identity = first.advice().map(|a| a.identity);
        if expected_advice.is_some_and(|expected| Some(expected) != identity) {
            return Err(chunk_error(0, AdviceError::Identity));
        }
        let common = advised_execution(
            preprocessing,
            execution,
            chunks.len() == 1,
            (first_header.log_T, first.log_K_ram()),
            parameter_set,
            first.advice().map(|a| (a.identity.clone(), a.digest)),
            row,
        )?;
        // A package can have up to 2^20 chunks. Reopen the immutable headers
        // so at most one chunk's plan is live, even for repeated borrowed slices.
        let checked_chunk = |index: usize| {
            let chunk = chunks.get(index).ok_or(JoinError::Shape)?;
            let (header, checked) = admit(
                chunk.proof,
                preprocessing,
                chunk.statement,
                policy,
                common.as_ref(),
            )
            .map_err(|error| chunk_error(index, error))?;
            let retained = checked.admitted_registration().ok_or(JoinError::Shape)?;
            check_row_digest(row, retained.digest(), "statement registration")
                .map_err(|e| chunk_error(index, e))?;
            Ok::<_, JoinError>((header, checked))
        };
        let mut total_bound = 0u64;
        for index in 0..chunks.len() {
            let (header, _) = checked_chunk(index)?;
            total_bound = total_bound
                .checked_add(header.byte_bound())
                .ok_or(JoinError::Shape)?;
        }
        for (offset, (left, bytes)) in chunks.iter().zip(certificates).enumerate() {
            let cut = offset + 1;
            let n = snapshot_exponent(left.statement, cut)?;
            let bound = check_certificate(n, bytes)
                .map_err(|source| JoinError::Certificate { cut, source })?;
            total_bound = total_bound.checked_add(bound).ok_or(JoinError::Shape)?;
        }
        if total_bytes > total_bound {
            return Err(JoinError::Shape);
        }
        // No proof or certificate body decoder is reachable before the full census
        // and package bounds. These immutable slices are reused in the second pass.
        let cut_key = (!certificates.is_empty()).then(|| CutKey::new(preprocessing, parameter_set));
        let mut previous = None;
        let mut scratch = MerkleScratch::default();
        for index in 0..chunks.len() {
            let (header, checked) = checked_chunk(index)?;
            let started = observe.enabled().then(Instant::now);
            let log_ram = header.log_K_ram();
            let (_, receipt) = verify_stream::<S, BinaryJoltVerifierTranscript<'static>>(
                &checked,
                &header,
                common.as_ref(),
                &mut scratch,
            )
            .map_err(|error| chunk_error(index, error))?;
            if let Some(started) = started {
                observe.observe(VerifiedJoinEvent::Chunk {
                    index,
                    duration: started.elapsed(),
                    log_ram,
                    previous: previous
                        .as_ref()
                        .map(|(receipt, log_ram)| (receipt, *log_ram)),
                    advice: common.as_ref(),
                });
            }
            if let (Some((left, _)), Some(key)) = (previous, cut_key.as_ref()) {
                let started = observe.enabled().then(Instant::now);
                let offset = index.checked_sub(1).ok_or(JoinError::Shape)?;
                let left_chunk = chunks.get(offset).ok_or(JoinError::Shape)?;
                let n = snapshot_exponent(left_chunk.statement, index)?;
                let bytes = certificates.get(offset).ok_or(JoinError::Shape)?;
                let certificate = SnapshotCertificateBytes::from_bytes(n, bytes)
                    .map_err(|source| JoinError::Certificate { cut: index, source })?;
                key.verify(index, &left, &receipt, certificate)?;
                if let Some(started) = started {
                    observe.observe(VerifiedJoinEvent::Seam {
                        cut: index,
                        duration: started.elapsed(),
                    });
                }
            }
            previous = Some((receipt, log_ram));
        }
        check_halt(expected_halt_pc, final_pc)
    }
}

fn check_prefixes<S: BitsCommitmentScheme>(
    preprocessing: &VerifierPreprocessing<S>,
    chunks: &[ChunkBytes<'_>],
    policy: AdvicePolicy,
    n_max: u32,
) -> Result<(), JoinError> {
    let mut kind = None;
    for (index, chunk) in chunks.iter().enumerate() {
        let (actual, _) = check_kind(chunk.proof, preprocessing, policy)
            .map_err(|error| chunk_error(index, error))?;
        if *kind.get_or_insert(actual) != actual {
            let error = FormatError::DisallowedKind(actual as u8);
            return Err(chunk_error(index, ProofDecodeError::from(error)));
        }
    }
    let kind = kind.ok_or(JoinError::Shape)?;
    let advised = kind == ProofKind::Advised;
    let _ = preprocessing
        .integer_registration()
        .map_err(|error| chunk_error(0, ProofDecodeError::from(error)))?;
    // The package selects its row once, before any chunk header is read.
    let statement = chunks.first().ok_or(JoinError::Shape)?.statement;
    package_row(preprocessing, statement, advised, None, n_max, 0).map(drop)
}

pub(super) fn chunk_header<'a, 'b, Budget>(
    statement: &'a Statement,
    header: &'b Header<'_, Budget>,
) -> ChunkHeader<'a, 'b> {
    ChunkHeader {
        statement,
        parameter_set: Some(header.parameter_set()),
        log_T: header.log_T(),
        log_K_ram: header.log_K_ram(),
        advice: header.advice().map(|binding| CensusAdvice {
            n_max: binding.n_max,
            digest: binding.digest,
            identity: binding.identity,
        }),
        genesis_body: header.advice().is_some() && !statement.role().has_input(),
    }
}

fn snapshot_exponent(statement: &Statement, cut: usize) -> Result<u8, JoinError> {
    statement
        .continuation
        .as_ref()
        .and_then(|block| block.snapshot_out())
        .map(|snapshot| snapshot.n())
        .ok_or(JoinError::Seam { cut })
}
