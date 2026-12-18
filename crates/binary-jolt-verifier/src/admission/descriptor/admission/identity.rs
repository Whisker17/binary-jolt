//! Admission of a single framed input, including identities supplied outside its wire bytes.

use crate::{
    admission::descriptor::{DescriptorDigest, DomainError, RegistrationDescriptor},
    bitz::plan::BitzVersion,
    error::ProofDecodeError,
    format::ProofKind,
    proof::read_trace_exponent,
    statement::PinnedIntegerRecipe,
};
use binary_jolt_arith::TraceExponent;

/// A framed proof payload split into its registration digest, if its kind carries one,
/// and its body.
pub(crate) struct Prefix<'a> {
    kind: ProofKind,
    digest: Option<DescriptorDigest>,
    body: &'a [u8],
}

impl<'a> Prefix<'a> {
    // Keep frame extraction out of the verifier's large guest stack frame.
    #[inline(never)]
    pub(crate) fn read(kind: ProofKind, payload: &'a [u8]) -> Result<Self, ProofDecodeError> {
        let (digest, body) = if matches!(kind, ProofKind::Advised) {
            (None, payload)
        } else {
            let (digest, body) = payload
                .split_first_chunk::<32>()
                .ok_or(ProofDecodeError::Truncated)?;
            (Some(DescriptorDigest(*digest)), body)
        };
        Ok(Self { kind, digest, body })
    }

    /// Checks the registration digest and trace exponent before parsing any dimensions.
    pub(crate) fn check(
        self,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<Frame<'a>, ProofDecodeError> {
        if let Some(digest) = self.digest {
            check_row_digest(row, digest, "header registration")?;
        }
        let (log_T, body) = read_trace_exponent(self.body, row)?;
        Ok(Frame {
            kind: self.kind,
            log_T,
            body,
        })
    }

    /// Requires a carried digest to equal `row`'s, then binds the recipe.
    pub(crate) fn admit(
        self,
        row: Option<RegistrationDescriptor>,
        recipe: Recipe<'_>,
    ) -> Result<Admitted<'a>, ProofDecodeError> {
        self.check(row.as_ref())?.with_row(row).bind(recipe)
    }
}

/// An execution body following its admitted registration and trace exponent.
#[derive(Clone, Copy)]
pub(crate) struct Frame<'a> {
    pub(crate) log_T: TraceExponent,
    kind: ProofKind,
    body: &'a [u8],
}

impl<'a> Frame<'a> {
    /// Pairs the frame with the row its digest was checked against.
    pub(crate) fn with_row(self, row: Option<RegistrationDescriptor>) -> Admitted<'a> {
        Admitted { row, frame: self }
    }

    pub(crate) fn body(&self) -> &'a [u8] {
        self.body
    }
    pub(crate) fn kind(&self) -> ProofKind {
        self.kind
    }
}

/// A pinned recipe and the trusted program key digest it must name.
pub(crate) type Recipe<'r> = Option<(&'r PinnedIntegerRecipe, Option<&'r [u8; 32]>)>;

#[derive(Clone)]
pub(crate) struct Admitted<'a> {
    row: Option<RegistrationDescriptor>,
    frame: Frame<'a>,
}

impl<'a> Admitted<'a> {
    /// Binds a pinned recipe's shape, key and compiled geometry to the admitted row.
    fn bind(self, recipe: Recipe<'_>) -> Result<Self, ProofDecodeError> {
        let Some((recipe, key)) = recipe else {
            return Ok(self);
        };
        let shape = recipe.shape();
        self.check_digest(DescriptorDigest(shape.descriptor), "pinned registration")?;
        self.check_version(Some(shape.version))?;
        if key != Some(&shape.key) {
            return Err(DomainError::Context("pinned program key").into());
        }
        if let Some(geometry) = recipe.integer_geometry() {
            self.check_digest(
                DescriptorDigest(geometry.registration_digest),
                "pinned geometry registration",
            )?;
            self.check_version(geometry.version.map(|version| version.get()))?;
        }
        Ok(self)
    }

    pub(crate) fn frame(&self) -> &Frame<'a> {
        &self.frame
    }
    pub(crate) fn body(&self) -> &'a [u8] {
        self.frame.body
    }
    pub(crate) fn row(&self) -> Option<&RegistrationDescriptor> {
        self.row.as_ref()
    }
    pub(crate) fn registered(&self) -> Result<&RegistrationDescriptor, DomainError> {
        self.row().ok_or(DomainError::NotAdmitted)
    }

    pub(crate) fn check_version(&self, supplied: Option<u16>) -> Result<(), DomainError> {
        check_integer_version(self.registered()?, supplied)
    }

    pub(crate) fn check_digest(
        &self,
        digest: DescriptorDigest,
        mismatch: &'static str,
    ) -> Result<(), ProofDecodeError> {
        check_row_digest(self.row(), digest, mismatch)
    }
}

/// Requires a supplied digest to equal the digest of the row admitted for its object.
pub(crate) fn check_row_digest(
    row: Option<&RegistrationDescriptor>,
    digest: DescriptorDigest,
    mismatch: &'static str,
) -> Result<(), ProofDecodeError> {
    if row.is_some_and(|row| row.digest() == digest) {
        return Ok(());
    }
    Err(DomainError::Context(mismatch).into())
}

pub(crate) fn check_integer_version(
    row: &RegistrationDescriptor,
    supplied: Option<u16>,
) -> Result<(), DomainError> {
    let configuration = row.fields().configuration;
    if (configuration.m() || configuration.xbigint())
        && supplied == Some(BitzVersion::DESCRIPTOR_VERSION)
    {
        Ok(())
    } else {
        Err(DomainError::NotAdmitted)
    }
}

#[cfg(test)]
mod tests;
