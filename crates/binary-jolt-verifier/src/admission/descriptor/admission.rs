//! One constructor admits descriptor bytes under the caller's `DescriptorPolicy`. The
//! policy, not a pinned digest, decides which descriptors a verifier accepts.

mod identity;
pub(crate) use identity::{check_integer_version, check_row_digest, Admitted, Frame, Prefix};

use super::policy::{AdmittedDescriptor, DescriptorPolicy};
use super::{DomainError, RegistrationDescriptor};
use crate::admission::AdmissionError;
use crate::join::MAX_EXECUTION_CHUNKS;

use super::{
    continuation::profile::{ContinuationProfile, CERTIFIED_PROFILES},
    DescriptorDigest,
};
#[cfg(any(test, feature = "test-utils"))]
use crate::{
    admission::descriptor::{ContinuationScope, SHA3_HASH_SUITE},
    commitment::BitsCommitmentScheme,
    program::ProgramMode,
};
use binary_jolt_arith::Configuration;

pub const CONTINUATION_ADVICE_CHUNK_CAP: u32 = MAX_EXECUTION_CHUNKS;

/// The descriptor a verifier object may be built under.
///
/// Trust boundary: the verifier must reject every invalid input and accept every valid
/// one. An admission holds one descriptor that passed a `DescriptorPolicy`'s
/// checks. `AdmittedDescriptor` states what its digest guarantees for sidecar bytes and
/// for the trusted guest build. Admission is decided when a verifier object is built (preprocessing,
/// a key, prover preprocessing, a pinned-shape check) and holds for that object's
/// lifetime: the object carries its admitted row, and no use-time path resolves the same
/// identity again. A supplied digest is compared with the carried row by equality, and
/// any difference is one context mismatch. Retry, observer and transcript rules apply
/// only to effects reachable from an admission boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Admission {
    policy: DescriptorPolicy,
    descriptor: AdmittedDescriptor,
}

impl Admission {
    /// An experimental fixture for tests of this scheme and program mode.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn fixture<S: BitsCommitmentScheme>(
        configuration: Configuration,
        mode: ProgramMode,
    ) -> Self {
        Self::fixture_under::<S>(configuration, mode, ContinuationScope::SingleOnly, None)
    }

    /// Extends the Single fixture to cover a RAM exponent under test.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn fixture_with_ram<S: BitsCommitmentScheme>(
        configuration: Configuration,
        mode: ProgramMode,
        log_ram: u8,
    ) -> Self {
        Self::fixture_under::<S>(
            configuration,
            mode,
            ContinuationScope::SingleOnly,
            Some(log_ram),
        )
    }

    /// Native chunk tests need a separate scope because their release fixtures are Single-only.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn chunk_fixture<S: BitsCommitmentScheme>(
        configuration: Configuration,
        mode: ProgramMode,
    ) -> Self {
        let scope = if configuration.m() || configuration.xbigint() {
            ContinuationScope::SingleOnly
        } else {
            ContinuationScope::TestChunks
        };
        Self::fixture_under::<S>(configuration, mode, scope, None)
    }

    #[cfg(any(test, feature = "test-utils"))]
    #[expect(
        clippy::expect_used,
        reason = "test fixtures require a registered scheme and configuration"
    )]
    fn fixture_under<S: BitsCommitmentScheme>(
        configuration: Configuration,
        mode: ProgramMode,
        scope: ContinuationScope,
        extra_ram: Option<u8>,
    ) -> Self {
        let mut fields =
            super::rows::fixture_fields(configuration, 1 << mode as u8, SHA3_HASH_SUITE)
                .expect("fixture configuration");
        if let Some(bits) = extra_ram {
            fields.sizes.ram_bits |= 1_u64.checked_shl(u32::from(bits)).expect("RAM exponent");
        }
        fields.continuation_scope = scope;
        fields.commitment_backend = S::BACKEND_ID.expect("fixture backend");
        if fields.commitment_backend != 1 {
            // Schemes without selectable trace parameters bind the baseline transcript.
            fields.parameter_set = 1;
        }
        Self::admit(DescriptorPolicy::experimental(), &fields.encode()).expect("fixture admission")
    }

    /// Admits the descriptor encoded by `bytes` under `policy`. This is the only public
    /// way to admit a descriptor.
    pub fn admit(policy: DescriptorPolicy, bytes: &[u8]) -> Result<Self, AdmissionError> {
        Self::admit_with_profiles(policy, bytes, CERTIFIED_PROFILES)
    }

    pub(super) fn admit_with_profiles(
        policy: DescriptorPolicy,
        bytes: &[u8],
        profiles: &'static [ContinuationProfile],
    ) -> Result<Self, AdmissionError> {
        let descriptor = policy.admit_row(bytes, profiles)?;
        Ok(Self { policy, descriptor })
    }

    #[cfg(test)]
    pub(crate) fn profiles(&self) -> &'static [ContinuationProfile] {
        self.descriptor.profiles
    }

    pub fn policy(&self) -> &DescriptorPolicy {
        &self.policy
    }

    /// The admitted row, if `digest` equals its digest. This binds a key or proof to the
    /// admitted descriptor; `AdmittedDescriptor` states where that digest comes from.
    pub fn resolve_row(
        &self,
        digest: &DescriptorDigest,
    ) -> Result<&RegistrationDescriptor, DomainError> {
        (self.descriptor.digest() == digest)
            .then(|| self.selected_row())
            .ok_or(DomainError::NotAdmitted)
    }

    /// The row carried by this admission.
    pub fn selected_row(&self) -> &RegistrationDescriptor {
        self.descriptor.descriptor()
    }

    /// The selected canonical advised row for this configuration.
    pub fn continuation_advice_row(
        &self,
        configuration: Configuration,
    ) -> Option<&RegistrationDescriptor> {
        self.advice_row(configuration, true)
    }

    /// Selects the admitted row for a single or continuing advised execution.
    pub fn advice_row(
        &self,
        configuration: Configuration,
        continuations: bool,
    ) -> Option<&RegistrationDescriptor> {
        Some(self.selected_row()).filter(|row| {
            row.fields().configuration == configuration
                && if continuations {
                    row.uses_joint_continuation_budget()
                } else {
                    row.supports_single_advice()
                }
        })
    }
}

impl RegistrationDescriptor {
    pub(crate) fn check_admitted_continuation_advice_scope(
        &self,
        n_max: u32,
    ) -> Result<(), DomainError> {
        if (1..=CONTINUATION_ADVICE_CHUNK_CAP).contains(&n_max)
            && self.uses_joint_continuation_budget()
        {
            return Ok(());
        }
        Err(DomainError::Context("advised continuation scope"))
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "tests construct valid rows")]
mod tests {
    use super::*;
    use crate::admission::descriptor::{rows, TEST_CONTINUATIONS};
    use crate::hash_suite::HashSuite;
    use binary_jolt_arith::{Addon, Configuration};

    // keep: (e) an admission resolves only the digest of the bytes its policy admitted, under either suite
    #[test]
    fn admission_resolves_only_the_admitted_bytes() {
        let fixture = rows::fixture(Configuration::RV64I.with(Addon::M), 1).unwrap();
        let other = rows::benchmark(Configuration::RV64I.with(Addon::M), 2).unwrap();
        let experimental = DescriptorPolicy::experimental();
        let admission = Admission::admit(experimental, &fixture.encode()).unwrap();
        assert_eq!(admission.resolve_row(&fixture.digest()), Ok(&fixture));
        let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
        let [(sha3, sha3_opt_in), (keccak, keccak_opt_in)] = HashSuite::ALL.map(|suite| {
            let block = rows::scoped_eth_block_for(configuration, suite).unwrap();
            let opt_in = Admission::admit(TEST_CONTINUATIONS, &block.encode()).unwrap();
            assert_eq!(opt_in.resolve_row(&block.digest()), Ok(&block));
            assert_eq!(
                Admission::admit_with_profiles(DescriptorPolicy::release(), &block.encode(), &[]),
                Err(AdmissionError::ContinuationNotCertified)
            );
            (block, opt_in)
        });
        assert_ne!(sha3.digest(), keccak.digest());
        for (admission, digest) in [
            (&sha3_opt_in, keccak.digest()),
            (&keccak_opt_in, sha3.digest()),
            (&admission, other.digest()),
            (&admission, sha3.digest()),
            (&admission, DescriptorDigest([0xff; 32])),
        ] {
            assert_eq!(
                admission.resolve_row(&digest),
                Err(DomainError::NotAdmitted)
            );
        }
    }

    // keep: (e) narrowing is covered, adding an unpriced trace is refused
    #[test]
    fn fixture_scope_checks_the_full_trace_mask() {
        let fixture = rows::fixture(Configuration::RV64I.with(Addon::M), 1).unwrap();
        let mut fields = fixture.fields().clone();
        fields.sizes.trace_bits = 1 << 8;
        assert!(DescriptorPolicy::release().admit(&fields.encode()).is_ok());
        fields.sizes.trace_bits |= 1 << 31;
        assert_eq!(
            DescriptorPolicy::release().admit(&fields.encode()),
            Err(AdmissionError::RouteUndefined)
        );
        fields.sizes.trace_bits |= 1 << 32;
        assert_eq!(
            RegistrationDescriptor::new(fields),
            Err(DomainError::Restriction("trace"))
        );
    }
}
