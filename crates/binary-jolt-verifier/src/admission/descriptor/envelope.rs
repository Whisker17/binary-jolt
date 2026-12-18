//! Registration binding for independently transported proof objects.

use super::{DescriptorDigest, DomainError};
use crate::{
    bitz::proof::IntegerContext,
    error::ProofDecodeError,
    format::{FormatError, ProofKind, PREFIX_BYTES},
};

pub const REGISTERED_PREFIX_BYTES: usize = PREFIX_BYTES + 32;

pub(super) fn check_registration(kind: ProofKind, present: bool) -> Result<(), FormatError> {
    let allowed = match kind {
        ProofKind::RegisteredNative | ProofKind::Integer | ProofKind::Bigint => present,
        ProofKind::Advised => !present,
        ProofKind::StagedNative | ProofKind::Arithmetic => true,
    };
    if allowed {
        Ok(())
    } else {
        Err(FormatError::UnsupportedPolicy)
    }
}

pub fn write_prefix(
    out: &mut Vec<u8>,
    digest: Option<DescriptorDigest>,
    kind: ProofKind,
) -> Result<(), ProofDecodeError> {
    check_registration(kind, digest.is_some())?;
    kind.write(out);
    if let Some(digest) = digest {
        out.extend_from_slice(&digest.0);
    }
    Ok(())
}

/// The trusted context determines whether the standalone part carries a registration.
pub fn read_prefix(
    bytes: &[u8],
    expected: Option<DescriptorDigest>,
    kind: ProofKind,
) -> Result<&[u8], ProofDecodeError> {
    let payload = kind.read(bytes)?;
    check_registration(kind, expected.is_some())?;
    match expected {
        Some(expected) => read_digest(payload, expected),
        None => Ok(payload),
    }
}

pub(crate) fn read_context_prefix<'a>(
    bytes: &'a [u8],
    context: &IntegerContext<'_>,
    kind: ProofKind,
) -> Result<&'a [u8], ProofDecodeError> {
    read_prefix(bytes, context.families().registration_digest(), kind)
}

pub(crate) fn read_digest(
    payload: &[u8],
    expected: DescriptorDigest,
) -> Result<&[u8], ProofDecodeError> {
    let (digest, body) = payload
        .split_first_chunk::<32>()
        .ok_or(ProofDecodeError::Truncated)?;
    if *digest != expected.0 {
        return Err(DomainError::Context("header registration").into());
    }
    Ok(body)
}

#[cfg(test)]
#[path = "envelope_tests.rs"]
mod tests;
