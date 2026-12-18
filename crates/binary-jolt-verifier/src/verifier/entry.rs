use super::MerkleScratch;
use crate::{
    advice::{AdviceError, AdvicePolicy, CheckedAdvisedExecution},
    commitment::BitsCommitmentScheme,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    proof::{admit_request, staged_stream, StreamAdmission},
    snapshot::SnapshotRequest,
    statement::{CheckedInputs, PinnedIntegerRecipe, Statement},
    transcript::{BinaryJoltVerifierTranscript, SessionTranscript},
};
use core::marker::PhantomData;
use sealed::{SealedRole, Token, TOKEN};

mod sealed {
    pub trait SealedRole {}

    pub struct Token(());
    pub(super) const TOKEN: Token = Token(());
}

pub trait Role: SealedRole {
    type Verified;
}

/// A Single with the caller's policy for untrusted genesis advice.
#[derive(Default)]
pub struct Single(pub AdvicePolicy);

impl SealedRole for Single {}
impl Role for Single {
    type Verified = ();
}

/// A single execution that returns the authenticated length of required advice.
pub struct RequiredSingle;

impl SealedRole for RequiredSingle {}
impl Role for RequiredSingle {
    type Verified = u64;
}

/// A chunk verified without advice or against a checked common execution.
#[derive(Default)]
pub struct Chunk<'a>(pub Option<&'a CheckedAdvisedExecution>);

impl SealedRole for Chunk<'_> {}
impl Role for Chunk<'_> {
    type Verified = ChunkReceipt;
}

impl Chunk<'_> {
    pub(crate) fn policy(&self) -> AdvicePolicy {
        if self.0.is_some() {
            AdvicePolicy::Require
        } else {
            AdvicePolicy::Forbid
        }
    }
}

/// Receipt produced only after every chunk check, including the opening.
pub struct ChunkReceipt {
    pub(crate) request_in: Option<SnapshotRequest>,
    pub(crate) request_out: Option<SnapshotRequest>,
    pub(crate) seal: Option<[u8; 32]>,
}

impl ChunkReceipt {
    pub fn request_in(&self) -> Option<&SnapshotRequest> {
        self.request_in.as_ref()
    }
    pub fn request_out(&self) -> Option<&SnapshotRequest> {
        self.request_out.as_ref()
    }
    pub fn seal(&self) -> Option<[u8; 32]> {
        self.seal
    }
}

pub type VerifiedChunk = <Chunk<'static> as Role>::Verified;

/// An execution proof source that can be admitted for role `R`.
pub trait ProofSource<S: BitsCommitmentScheme, R: Role> {
    #[doc(hidden)]
    fn run(self, role: R, _: Token) -> Result<R::Verified, BinaryJoltVerifierError>;
}

pub struct VerifyRequest<S, P, R> {
    source: P,
    role: R,
    protocol: PhantomData<S>,
}

impl<S, P, R> VerifyRequest<S, P, R> {
    fn new(source: P, role: R) -> Self {
        Self {
            source,
            role,
            protocol: PhantomData,
        }
    }
}

/// Verifies an execution and returns the output authenticated for its role.
///
/// ```compile_fail,E0277
/// use binary_jolt_verifier::{commitment::BitsCommitmentScheme, verifier::*};
/// fn single<S: BitsCommitmentScheme>(
///     request: VerifyRequest<S, PinnedChunkBytes<'_, S>, Single>,
/// ) {
///     let _ = verify(request);
/// }
/// ```
/// ```compile_fail,E0308
/// use binary_jolt_verifier::{
///     commitment::BitsCommitmentScheme,
///     verifier::{ProofSource, Single},
/// };
///
/// fn verified<S: BitsCommitmentScheme, P: ProofSource<S, Single>>(proof: P) -> bool {
///     proof.run(Single::default(), || {}).is_ok()
/// }
/// ```
///
/// ```
/// use binary_jolt_verifier::{
///     commitment::BitsCommitmentScheme,
///     verifier::{verify, Bytes, Single, VerifyRequest},
/// };
///
/// fn single<S: BitsCommitmentScheme>(request: VerifyRequest<S, Bytes<'_, S>, Single>) -> bool {
///     verify(request).is_ok()
/// }
/// ```
pub fn verify<S: BitsCommitmentScheme, P: ProofSource<S, R>, R: Role>(
    request: VerifyRequest<S, P, R>,
) -> Result<R::Verified, BinaryJoltVerifierError> {
    request.source.run(request.role, TOKEN)
}

#[expect(
    clippy::large_enum_variant,
    reason = "the pinned route carries its recipe without a separate allocation"
)]
pub enum ByteAdmission {
    Execution,
    Integer,
    PinnedInteger(PinnedIntegerRecipe),
}

#[doc(hidden)]
pub struct Encoded<'a, S: BitsCommitmentScheme, A, O> {
    preprocessing: &'a VerifierPreprocessing<S>,
    statement: &'a Statement,
    bytes: &'a [u8],
    admission: A,
    observer: O,
}

pub type Bytes<'a, S, O = fn()> = Encoded<'a, S, ByteAdmission, O>;
pub type PinnedChunkBytes<'a, S, O = fn()> = Encoded<'a, S, PinnedIntegerRecipe, O>;

impl<'a, S: BitsCommitmentScheme, A, R> VerifyRequest<S, Encoded<'a, S, A, fn()>, R> {
    /// Runs the callback after header admission and before reading the first stage.
    pub fn on_decoded<O: FnOnce()>(self, observer: O) -> VerifyRequest<S, Encoded<'a, S, A, O>, R> {
        let Encoded {
            preprocessing,
            statement,
            bytes,
            admission,
            observer: _,
        } = self.source;
        VerifyRequest::new(
            Encoded {
                preprocessing,
                statement,
                bytes,
                admission,
                observer,
            },
            self.role,
        )
    }
}

/// A standalone native stream whose integer declarations come from a trusted statement.
pub struct Staged<'a, S: BitsCommitmentScheme> {
    context: &'a CheckedInputs<'a, S>,
    bytes: &'a [u8],
}

impl<'a, S: BitsCommitmentScheme> VerifyRequest<S, Staged<'a, S>, Single> {
    pub fn staged(context: &'a CheckedInputs<'a, S>, bytes: &'a [u8]) -> Self {
        Self::new(Staged { context, bytes }, Single(AdvicePolicy::Forbid))
    }
}

impl<S: BitsCommitmentScheme> ProofSource<S, Single> for Staged<'_, S> {
    fn run(self, _: Single, _: Token) -> Result<(), BinaryJoltVerifierError> {
        let body = staged_stream(self.context, self.bytes)?;
        super::verify_body::<S, BinaryJoltVerifierTranscript<'static>>(
            self.context,
            body,
            None,
            &mut MerkleScratch::default(),
        )
        .map(drop)
    }
}

impl<'a, S: BitsCommitmentScheme> VerifyRequest<S, Bytes<'a, S>, Single> {
    pub fn bytes(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        bytes: &'a [u8],
        admission: ByteAdmission,
        role: Single,
    ) -> Self {
        Self::new(
            Encoded {
                preprocessing,
                statement,
                bytes,
                admission,
                observer: || {},
            },
            role,
        )
    }
}

impl<'a, S: BitsCommitmentScheme> VerifyRequest<S, Bytes<'a, S>, Chunk<'a>> {
    pub fn chunk_bytes(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        bytes: &'a [u8],
        role: Chunk<'a>,
    ) -> Self {
        Self::new(
            Encoded {
                preprocessing,
                statement,
                bytes,
                admission: ByteAdmission::Execution,
                observer: || {},
            },
            role,
        )
    }
}

impl<S: BitsCommitmentScheme, A, O: FnOnce()> Encoded<'_, S, A, O> {
    fn run_stream<T: SessionTranscript>(
        self,
        policy: AdvicePolicy,
        common: Option<&CheckedAdvisedExecution>,
        route: impl FnOnce(A) -> StreamAdmission,
    ) -> Result<(T, VerifiedChunk, Option<u64>), BinaryJoltVerifierError> {
        let (header, checked) = admit_request(
            self.bytes,
            self.preprocessing,
            self.statement,
            policy,
            common,
            route(self.admission),
        )?;
        (self.observer)();
        let (transcript, receipt) =
            super::verify_stream::<S, T>(&checked, &header, common, &mut MerkleScratch::default())?;
        let length = header
            .advice()
            .map(|fields| fields.identity.region().byte_length());
        Ok((transcript, receipt, length))
    }
}

impl<S: BitsCommitmentScheme, O: FnOnce()> ProofSource<S, Single> for Bytes<'_, S, O> {
    fn run(self, role: Single, _: Token) -> Result<(), BinaryJoltVerifierError> {
        self.run_stream::<BinaryJoltVerifierTranscript<'static>>(
            role.0,
            None,
            StreamAdmission::Single,
        )
        .map(drop)
    }
}

#[cfg(any(test, feature = "test-utils"))]
/// Replays the same byte stream and admission checks as single-proof verification.
pub fn replay_bytes<T: SessionTranscript, S: BitsCommitmentScheme>(
    request: VerifyRequest<S, Bytes<'_, S>, Single>,
) -> Result<T, BinaryJoltVerifierError> {
    let (transcript, _, _) =
        request
            .source
            .run_stream::<T>(request.role.0, None, StreamAdmission::Single)?;
    Ok(transcript)
}

#[cfg(any(test, feature = "test-utils"))]
/// Replays chunk verification with the same registration and shared advice checks.
pub fn replay_chunk_bytes<T: SessionTranscript, S: BitsCommitmentScheme>(
    request: VerifyRequest<S, Bytes<'_, S>, Chunk<'_>>,
) -> Result<T, BinaryJoltVerifierError> {
    let (transcript, _, _) =
        request
            .source
            .run_stream::<T>(request.role.policy(), request.role.0, |_| {
                StreamAdmission::Chunk(None)
            })?;
    Ok(transcript)
}

impl<S: BitsCommitmentScheme, O: FnOnce()> ProofSource<S, Chunk<'_>> for Bytes<'_, S, O> {
    fn run(self, role: Chunk<'_>, _: Token) -> Result<VerifiedChunk, BinaryJoltVerifierError> {
        let (_, receipt, _) = self.run_stream::<BinaryJoltVerifierTranscript<'static>>(
            role.policy(),
            role.0,
            |_| StreamAdmission::Chunk(None),
        )?;
        Ok(receipt)
    }
}

impl<'a, S: BitsCommitmentScheme> VerifyRequest<S, Bytes<'a, S>, RequiredSingle> {
    pub fn required_bytes(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        bytes: &'a [u8],
    ) -> Self {
        Self::new(
            Encoded {
                preprocessing,
                statement,
                bytes,
                admission: ByteAdmission::Execution,
                observer: || {},
            },
            RequiredSingle,
        )
    }
}

impl<S: BitsCommitmentScheme, O: FnOnce()> ProofSource<S, RequiredSingle> for Bytes<'_, S, O> {
    fn run(self, _: RequiredSingle, _: Token) -> Result<u64, BinaryJoltVerifierError> {
        let (_, _, length) = self.run_stream::<BinaryJoltVerifierTranscript<'static>>(
            AdvicePolicy::Require,
            None,
            StreamAdmission::Single,
        )?;
        length.ok_or(AdviceError::Required.into())
    }
}

impl<'a, S: BitsCommitmentScheme> VerifyRequest<S, PinnedChunkBytes<'a, S>, Chunk<'a>> {
    pub fn pinned_chunk(
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        bytes: &'a [u8],
        recipe: PinnedIntegerRecipe,
        common: &'a CheckedAdvisedExecution,
    ) -> Self {
        Self::new(
            Encoded {
                preprocessing,
                statement,
                bytes,
                admission: recipe,
                observer: || {},
            },
            Chunk(Some(common)),
        )
    }
}

impl<S: BitsCommitmentScheme, O: FnOnce()> ProofSource<S, Chunk<'_>>
    for PinnedChunkBytes<'_, S, O>
{
    fn run(self, role: Chunk<'_>, _: Token) -> Result<VerifiedChunk, BinaryJoltVerifierError> {
        let common = role.0.ok_or(AdviceError::Required)?;
        let (_, receipt, _) = self.run_stream::<BinaryJoltVerifierTranscript<'static>>(
            AdvicePolicy::Require,
            Some(common),
            |recipe| StreamAdmission::Chunk(Some(recipe)),
        )?;
        Ok(receipt)
    }
}

/// Verify a received child, or collect the prime certificate for a producer-issued child.
#[cfg(not(target_os = "zkvm"))]
pub fn check_packed_child<S: BitsCommitmentScheme>(
    bytes: &[u8],
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    common: Option<&CheckedAdvisedExecution>,
    verify: bool,
) -> Result<(), BinaryJoltVerifierError> {
    check_packed_child_with_header(bytes, preprocessing, statement, common, verify, |_, _| {})
}

#[cfg(not(target_os = "zkvm"))]
use crate::{admission::descriptor::RegistrationDescriptor, proof::Header};

/// Inspect the admitted shape without decoding a child twice. Discard observations
/// if verification subsequently fails.
#[cfg(not(target_os = "zkvm"))]
pub fn check_packed_child_with_header<S: BitsCommitmentScheme>(
    bytes: &[u8],
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    common: Option<&CheckedAdvisedExecution>,
    verify: bool,
    inspect: impl FnOnce(&Header<'_>, &RegistrationDescriptor),
) -> Result<(), BinaryJoltVerifierError> {
    use crate::bitz::prime::recording_prime_advice;
    let route = if common.is_some() {
        StreamAdmission::Chunk(None)
    } else {
        StreamAdmission::Single(ByteAdmission::Execution)
    };
    let (header, checked) = admit_request(
        bytes,
        preprocessing,
        statement,
        AdvicePolicy::Require,
        common,
        route,
    )?;
    let row = checked
        .admitted_registration()
        .ok_or(AdviceError::Admission)?;
    inspect(&header, row);
    if verify {
        return super::verify_stream::<S, BinaryJoltVerifierTranscript<'static>>(
            &checked,
            &header,
            common,
            &mut MerkleScratch::default(),
        )
        .map(drop);
    }
    let binding = header.advice().ok_or(AdviceError::Required)?;
    let set = header.parameter_set();
    let single;
    let common = if let Some(common) = common {
        common
    } else {
        single = CheckedAdvisedExecution::new(
            &checked,
            row,
            binding.n_max,
            set,
            binding.identity.clone(),
            false,
        )?;
        &single
    };
    common.check_chunk_with_registration(&checked, set, binding, row)?;
    if recording_prime_advice() {
        producer_certificate(super::commitments::record_admitted_prime(
            &header,
            &checked,
            Some(common),
        ))?;
    }
    Ok(())
}

#[cfg(not(target_os = "zkvm"))]
fn producer_certificate(
    result: Result<(), BinaryJoltVerifierError>,
) -> Result<(), BinaryJoltVerifierError> {
    use crate::bitz::{front::FrontError, prime::PrimeError};
    // The recipient verifies the proof. Only a certificate-generation failure stops packing.
    if let Err(
        error @ BinaryJoltVerifierError::Integer(FrontError::Prime(PrimeError::Certificate)),
    ) = result
    {
        return Err(error);
    }
    Ok(())
}

#[cfg(all(feature = "observe-openings", not(target_os = "zkvm")))]
mod openings {
    use crate::statement::FamilyDescriptor;
    use jolt_field::F128;
    use std::cell::RefCell;

    pub struct ObservedOpening {
        pub table: &'static str,
        pub row: Vec<F128>,
        pub column: Vec<F128>,
    }

    pub struct ObservedProof {
        pub families: FamilyDescriptor,
        pub final_pc: u64,
        pub openings: Vec<ObservedOpening>,
    }
    std::thread_local! {
        static OPENINGS: RefCell<Option<Vec<ObservedProof>>> = const { RefCell::new(None) };
    }

    /// Returns admitted geometry and opening points from successful verification.
    pub fn observe_openings<T, E>(
        verify: impl FnOnce() -> Result<T, E>,
    ) -> Result<(T, Vec<ObservedProof>), E> {
        struct Restore(Option<Vec<ObservedProof>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = OPENINGS.replace(self.0.take());
            }
        }
        let _restore = Restore(OPENINGS.replace(Some(Vec::new())));
        let verified = verify()?;
        Ok((verified, OPENINGS.take().unwrap_or_default()))
    }

    pub(crate) fn record_geometry(families: &FamilyDescriptor, final_pc: u64) {
        OPENINGS.with_borrow_mut(|active| {
            if let Some(active) = active {
                active.push(ObservedProof {
                    families: families.clone(),
                    final_pc,
                    openings: Vec::new(),
                });
            }
        });
    }

    pub(crate) fn record_opening(table: &'static str, row: &[F128], column: &[F128]) {
        OPENINGS.with_borrow_mut(|active| {
            if let Some(proof) = active.as_mut().and_then(|proofs| proofs.last_mut()) {
                proof.openings.push(ObservedOpening {
                    table,
                    row: row.to_vec(),
                    column: column.to_vec(),
                });
            }
        });
    }
}
#[cfg(all(feature = "observe-openings", not(target_os = "zkvm")))]
pub use openings::{observe_openings, ObservedProof};
#[cfg(all(feature = "observe-openings", not(target_os = "zkvm")))]
pub(super) use openings::{record_geometry, record_opening};

#[cfg(all(test, not(target_os = "zkvm")))]
mod tests {
    use super::*;
    use crate::bitz::{front::FrontError, prime::PrimeError};

    // keep: (a) producer packing forwards certificate failures and leaves proof checks to the recipient
    #[test]
    fn producer_reports_prime_certificate_failures() {
        let record = |error| producer_certificate(Err(FrontError::Prime(error).into()));
        assert!(producer_certificate(Ok(())).is_ok());
        assert!(record(PrimeError::GrindFailed).is_ok());
        assert!(matches!(
            record(PrimeError::Certificate),
            Err(BinaryJoltVerifierError::Integer(FrontError::Prime(
                PrimeError::Certificate
            )))
        ));
    }
}
