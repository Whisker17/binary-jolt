//! Descriptor admission by route, certified domain and continuation policy.

use super::{
    admission::CONTINUATION_ADVICE_CHUNK_CAP,
    continuation::profile::{covers_domain, ContinuationProfile, CERTIFIED_PROFILES},
    route::Route,
    SOUNDNESS_CERTIFICATE,
};
use super::{
    DescriptorDigest, DescriptorFields, DomainError, RegistrationDescriptor, MAX_DESCRIPTOR_BYTES,
};
use crate::admission::AdmissionError;

/// How a policy treats Advised (multi-chunk) descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinuationPolicy {
    /// Refuses an Advised descriptor unless a certified profile exists for it. The
    /// release default.
    RequireCertified,
    /// Caller opt-in for Advised descriptors without a certified profile, with
    /// `chunk_cap <= CONTINUATION_ADVICE_CHUNK_CAP`. The continuation gate also refuses every
    /// horizon above `chunk_cap`, whichever profile would otherwise admit it.
    Experimental { chunk_cap: u32 },
}

impl ContinuationPolicy {
    /// Whether the caller's cap admits a horizon of `n_max` chunks. `RequireCertified`
    /// sets no cap of its own; the certified profile bounds the horizon.
    pub const fn allows_horizon(self, n_max: u32) -> bool {
        match self {
            Self::RequireCertified => true,
            Self::Experimental { chunk_cap } => n_max <= chunk_cap,
        }
    }
}

/// Test tooling can opt out of cell coverage while retaining all other checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CataloguePolicy {
    RequireCoverage,
    #[cfg(any(test, feature = "test-utils"))]
    TestUnlisted,
}

/// What a verifier is willing to admit. Built by the caller; it names no workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorPolicy {
    pub catalogue: CataloguePolicy,
    pub continuation: ContinuationPolicy,
}

/// A descriptor that passed the policy checks. Construction is private to this module,
/// so holding one proves the checks ran.
///
/// Digest contract: `DescriptorPolicy::admit` recomputes the digest from the admitted
/// bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedDescriptor {
    descriptor: RegistrationDescriptor,
    #[cfg(test)]
    pub(super) profiles: &'static [ContinuationProfile],
}

impl AdmittedDescriptor {
    /// The admitted digest; see the type's digest contract.
    pub fn digest(&self) -> &DescriptorDigest {
        &self.descriptor.digest
    }

    pub fn fields(&self) -> &DescriptorFields {
        self.descriptor.fields()
    }

    pub const fn descriptor(&self) -> &RegistrationDescriptor {
        &self.descriptor
    }
}

#[cfg(test)]
pub(crate) const TEST_CONTINUATIONS: DescriptorPolicy =
    DescriptorPolicy::with_continuations(CONTINUATION_ADVICE_CHUNK_CAP);

impl DescriptorPolicy {
    /// Require certificate coverage and certified continuation profiles.
    pub const fn release() -> Self {
        Self {
            catalogue: CataloguePolicy::RequireCoverage,
            continuation: ContinuationPolicy::RequireCertified,
        }
    }

    /// Opts into uncertified continuations while retaining release descriptor checks.
    pub const fn with_continuations(chunk_cap: u32) -> Self {
        Self {
            continuation: ContinuationPolicy::Experimental { chunk_cap },
            ..Self::release()
        }
    }

    /// Test-only policy for parameter-valid rows outside the certificate.
    #[cfg(any(test, feature = "test-utils"))]
    pub const fn experimental() -> Self {
        Self {
            catalogue: CataloguePolicy::TestUnlisted,
            continuation: ContinuationPolicy::Experimental {
                chunk_cap: CONTINUATION_ADVICE_CHUNK_CAP,
            },
        }
    }

    /// Admits canonical descriptor bytes. More than `MAX_DESCRIPTOR_BYTES` is refused
    /// before decoding. The digest is recomputed from `bytes`;
    /// nothing else the caller supplies enters it.
    pub fn admit(&self, bytes: &[u8]) -> Result<AdmittedDescriptor, AdmissionError> {
        self.admit_row(bytes, CERTIFIED_PROFILES)
    }

    pub(super) fn admit_row(
        &self,
        bytes: &[u8],
        profiles: &'static [ContinuationProfile],
    ) -> Result<AdmittedDescriptor, AdmissionError> {
        if bytes.len() > MAX_DESCRIPTOR_BYTES {
            return Err(AdmissionError::DescriptorBytes(
                DomainError::DescriptorLength,
            ));
        }
        // All fields have a fixed-width, injective encoding. Decode rejects
        // noncanonical flags and trailing bytes before the original bytes are hashed.
        let fields = DescriptorFields::decode(bytes).map_err(AdmissionError::DescriptorBytes)?;
        RegistrationDescriptor::check_parameters(&fields)?;
        let route = fields
            .classify_route()
            .ok_or(AdmissionError::RouteUndefined)?;
        if self.catalogue == CataloguePolicy::RequireCoverage
            && !SOUNDNESS_CERTIFICATE.covers(&fields, route)
        {
            return Err(AdmissionError::RouteUndefined);
        }
        match route {
            Route::AdvisedChunks => match self.continuation {
                ContinuationPolicy::RequireCertified => {
                    if !covers_domain(profiles, &fields) {
                        return Err(AdmissionError::ContinuationNotCertified);
                    }
                }
                ContinuationPolicy::Experimental { chunk_cap } => {
                    if chunk_cap > CONTINUATION_ADVICE_CHUNK_CAP {
                        return Err(AdmissionError::ChunkCapExceeded {
                            cap: chunk_cap,
                            limit: CONTINUATION_ADVICE_CHUNK_CAP,
                        });
                    }
                }
            },
            #[cfg(any(test, feature = "test-utils"))]
            Route::TestChunks => {}
            Route::Single | Route::AdvisedSingle | Route::SingleAdvice => {}
        }
        let descriptor = RegistrationDescriptor::with_route(
            fields,
            Some(route),
            DescriptorDigest::of_bytes(bytes),
        );
        Ok(AdmittedDescriptor {
            descriptor,
            #[cfg(test)]
            profiles,
        })
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests construct valid rows and edit fixed descriptor offsets"
)]
mod tests;
