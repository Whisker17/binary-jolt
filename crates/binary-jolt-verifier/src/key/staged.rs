//! Explicit descriptor binding for the staged key envelope.

use super::{KeyError, ProgramKey, ProgramMetadata};
use crate::admission::descriptor::{
    admission::Admission, DescriptorDigest, DomainError, RegistrationDescriptor,
};
use crate::commitment::BitsCommitmentScheme;
use crate::format::{FormatError, KeyKind};
use crate::program::ProgramMode;
use crate::transcript::{static_descriptor_session, SessionTranscript};

pub(crate) fn check_metadata<S: BitsCommitmentScheme>(
    admission: &Admission,
    digest: DescriptorDigest,
    metadata: &ProgramMetadata,
    mode: ProgramMode,
) -> Result<(), DomainError> {
    admission
        .resolve_row(&digest)?
        .validate_metadata::<S>(metadata, mode)
}

/// Inspects a registered key before selecting from the caller's admitted rows.
pub fn registered_key_prefix(bytes: &[u8]) -> Result<(DescriptorDigest, &[u8]), FormatError> {
    let (digest, payload) = KeyKind::Registered
        .read(bytes)?
        .split_first_chunk::<32>()
        .ok_or(FormatError::Truncated)?;
    Ok((DescriptorDigest(*digest), payload))
}

impl<S: BitsCommitmentScheme> ProgramKey<S> {
    /// Checks explicit descriptor admission and static geometry before table allocation.
    pub fn check_descriptor_context(
        digest: DescriptorDigest,
        metadata: &ProgramMetadata,
        admission: &Admission,
    ) -> Result<(), KeyError<S::Error>> {
        check_metadata::<S>(admission, digest, metadata, ProgramMode::Committed)?;
        metadata.validate().map_err(KeyError::with_scheme)
    }

    /// Replays the static commit under the caller's explicitly selected descriptor.
    pub fn new_descriptor(
        setup: &S::VerifierSetup,
        digest: DescriptorDigest,
        program_digest: [u8; 32],
        metadata: ProgramMetadata,
        static_key: S::StaticKey,
        admission: &Admission,
    ) -> Result<Self, KeyError<S::Error>> {
        let row = admission.resolve_row(&digest)?;
        Self::new_under(setup, program_digest, metadata, static_key, row)
    }

    /// Admits the expected identity, then requires the wire digest to equal it before
    /// reading metadata or scheme bytes.
    pub fn from_bytes_descriptor(
        setup: &S::VerifierSetup,
        expected: DescriptorDigest,
        bytes: &[u8],
        admission: &Admission,
    ) -> Result<Self, KeyError<S::Error>> {
        let (digest, body) = registered_key_prefix(bytes)?;
        let row = admission.resolve_row(&expected)?;
        if digest != row.digest() {
            return Err(DomainError::Context("key registration").into());
        }
        Self::read_under(setup, row.fields().configuration, body, row)
    }

    pub fn descriptor_digest(&self) -> DescriptorDigest {
        self.descriptor
    }
}

/// Starts static commitment with the envelope version and explicit registration digest.
/// The caller must use the same digest when constructing the resulting key.
pub fn static_transcript_descriptor<T: SessionTranscript>(
    digest: DescriptorDigest,
    program_digest: &[u8; 32],
    metadata: &ProgramMetadata,
    admission: &Admission,
) -> Result<T, KeyError> {
    // The transcript API is scheme independent; scheme-specific context is checked by
    // the producer before table allocation and by ProgramKey before commit verification.
    let descriptor = admission.resolve_row(&digest)?;
    static_transcript_admitted(descriptor, program_digest, metadata)
}

pub(super) fn static_transcript_admitted<T: SessionTranscript>(
    descriptor: &RegistrationDescriptor,
    program_digest: &[u8; 32],
    metadata: &ProgramMetadata,
) -> Result<T, KeyError> {
    if descriptor.fields().configuration != metadata.profile.configuration()
        || descriptor.fields().program_modes & 2 == 0
    {
        return Err(DomainError::Context("static transcript").into());
    }
    metadata.validate()?;
    let [profile, pc_base, b, extent, lowest_address, image_start, m, _] = metadata.words();
    static_descriptor_session(
        descriptor.digest(),
        descriptor.hash_suite(),
        metadata.profile.configuration(),
        [
            profile,
            pc_base,
            b,
            extent,
            lowest_address,
            image_start,
            m,
            metadata.geometry.log_rows() as u64,
        ],
        *program_digest,
    )
    .map_err(|_| DomainError::Context("static transcript").into())
}
