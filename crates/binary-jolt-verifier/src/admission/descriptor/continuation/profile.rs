use core::ops::RangeInclusive;

#[cfg(test)]
use super::super::contains;
use super::super::{DescriptorFields, RegistrationDescriptor};
use crate::{
    admission::{Admission, ContinuationPolicy},
    error::BinaryJoltVerifierError,
    program::ProgramMode,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ContinuationProfile {
    pub(crate) mode: ProgramMode,
    configuration_mask: u16,
    pub(crate) suites: &'static [u16],
    pub(crate) parameter_set: u16,
    pub(crate) log_T: u8,
    pub(crate) ram_range: RangeInclusive<u8>,
    // In the configuration's canonical family order.
    pub(crate) family_bounds: &'static [u8],
    pub(crate) n_cap: u32,
}

include!("profiles_generated.rs");

const _: () = assert!(unique_profiles(CERTIFIED_PROFILES));

const fn unique_profiles(mut profiles: &[ContinuationProfile]) -> bool {
    while let Some((first, rest)) = profiles.split_first() {
        let mut others = rest;
        while let Some((other, tail)) = others.split_first() {
            if first.mode as u8 == other.mode as u8
                && first.configuration_mask == other.configuration_mask
                && first.parameter_set == other.parameter_set
                && first.log_T == other.log_T
            {
                return false;
            }
            others = tail;
        }
        profiles = rest;
    }
    true
}

pub(in crate::admission::descriptor) fn covers_domain(
    _profiles: &'static [ContinuationProfile],
    fields: &DescriptorFields,
) -> bool {
    #[cfg(test)]
    if !std::ptr::eq(_profiles, CERTIFIED_PROFILES) {
        return _profiles.iter().any(|profile| profile.compatible(fields));
    }
    certified_domain(fields)
}

impl RegistrationDescriptor {
    pub(crate) fn select_profile(
        &mut self,
        admission: &Admission,
        mode: ProgramMode,
        log_T: u8,
    ) -> Result<(), BinaryJoltVerifierError> {
        if self.uses_joint_continuation_budget() {
            // A later decode can require certification even for an experimental execution.
            let profile = self.profile_for(admission, mode, log_T);
            if profile.is_none()
                && admission.policy().continuation == ContinuationPolicy::RequireCertified
            {
                return Err(BinaryJoltVerifierError::ContinuationUncertified);
            }
            self.execution_profile = profile;
        }
        Ok(())
    }

    pub(crate) fn profile_for(
        &self,
        _admission: &Admission,
        mode: ProgramMode,
        log_T: u8,
    ) -> Option<&'static ContinuationProfile> {
        let fields = self.fields();
        #[cfg(test)]
        if !std::ptr::eq(_admission.profiles(), CERTIFIED_PROFILES) {
            return _admission.profiles().iter().find(|profile| {
                profile.mode == mode && profile.log_T == log_T && profile.compatible(fields)
            });
        }
        if let Some(profile) = self.execution_profile {
            return (profile.log_T == log_T && profile.mode == mode).then_some(profile);
        }
        certified_profile(
            mode,
            fields.configuration.mask(),
            fields.parameter_set,
            log_T,
        )
        .filter(|profile| profile.suites.contains(&fields.hash_suite))
    }
}

impl ContinuationProfile {
    #[cfg(test)]
    pub(crate) fn compatible(&self, fields: &DescriptorFields) -> bool {
        fields.program_modes & (1 << self.mode as u8) != 0
            && self.configuration_mask == fields.configuration.mask()
            && self.suites.contains(&fields.hash_suite)
            && self.parameter_set == fields.parameter_set
            && contains(fields.sizes.trace_bits, usize::from(self.log_T))
    }

    pub(crate) fn admits(
        &self,
        log_K_ram: Option<u8>,
        snapshots: [Option<u8>; 2],
        family_exponents: Option<&[u8]>,
        n_max: u32,
    ) -> bool {
        n_max <= self.n_cap
            && log_K_ram.is_none_or(|ram| self.ram_range.contains(&ram))
            && snapshots
                .into_iter()
                .flatten()
                .all(|n| self.ram_range.contains(&n))
            && family_exponents.is_none_or(|exponents| {
                exponents.len() == self.family_bounds.len()
                    && exponents
                        .iter()
                        .zip(self.family_bounds)
                        .all(|(exponent, bound)| exponent <= bound)
            })
    }
}

#[cfg(test)]
use super::super::{production::RV64IM_ALL_XBIGINT, REGISTERED_SET};

#[cfg(test)]
const fn profile(log_T: u8, n_cap: u32) -> ContinuationProfile {
    ContinuationProfile {
        mode: ProgramMode::Committed,
        configuration_mask: RV64IM_ALL_XBIGINT.mask(),
        suites: &[1, 2],
        parameter_set: REGISTERED_SET,
        log_T,
        ram_range: 6..=28,
        family_bounds: &[16; 8],
        n_cap,
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the block row and test profiles are valid fixtures"
)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        admission::{
            descriptor::{rows, RegistrationDescriptor},
            Admission, DescriptorPolicy,
        },
        continuation::Continuation,
        error::BinaryJoltVerifierError,
        hash_suite::HashSuite,
        key::ProgramKey,
        preprocessing::VerifierPreprocessing,
        snapshot::SnapshotIdentity,
        whir::WhirBits,
    };
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};

    // keep: (e) either endpoint can be outside the certified range before snapshot commitment
    #[test]
    fn snapshot_exponents_bound_both_sides_of_an_edge() {
        let p = profile(26, 2);
        for pair in [[Some(5), None], [None, Some(29)], [Some(6), Some(29)]] {
            assert!(!p.admits(Some(28), pair, None, 2));
        }
        assert!(p.admits(Some(28), [Some(6), Some(28)], None, 2));
    }

    #[cfg(feature = "test-utils")]
    pub(crate) const MIDDLE: &[ContinuationProfile] = &[ContinuationProfile {
        ram_range: 5..=28,
        family_bounds: &[17; 8],
        ..profile(26, 8)
    }];

    pub(crate) fn block_view(
        row: &RegistrationDescriptor,
        profiles: &'static [ContinuationProfile],
    ) -> VerifierPreprocessing<WhirBits> {
        let admission =
            Admission::admit_with_profiles(DescriptorPolicy::release(), &row.encode(), profiles)
                .unwrap();
        let key = ProgramKey::<WhirBits>::from_bytes_descriptor(
            &(),
            row.digest(),
            include_bytes!("../../../statement/bigint/shapes/block-key.bin"),
            &admission,
        )
        .unwrap();
        VerifierPreprocessing::committed(key, (), &admission)
    }

    // keep: (e) admitting a descriptor does not certify a hole in its trace mask
    #[test]
    fn missing_size_on_admitted_row() {
        const PROFILES: &[ContinuationProfile] = &[profile(24, 3), profile(26, 3)];
        for suite in HashSuite::ALL {
            let mut row = rows::scoped_eth_block_for(RV64IM_ALL_XBIGINT, suite).unwrap();
            let admission = Admission::admit_with_profiles(
                DescriptorPolicy::release(),
                &row.encode(),
                PROFILES,
            )
            .unwrap();
            let explicit =
                RecordEntries::new([
                    RecordEntry::new(RecordType::GfMultiply(0), 13, Some(13)).unwrap()
                ])
                .unwrap();
            row.check_capacities(25, &explicit).unwrap();
            assert!(matches!(
                row.select_profile(&admission, ProgramMode::Committed, 25),
                Err(BinaryJoltVerifierError::ContinuationUncertified)
            ));
            row.select_profile(&admission, ProgramMode::Committed, 24)
                .unwrap();
        }
    }

    // keep: (e) all dimensions of a chunk must fit the same certified profile
    #[test]
    fn certified_block_profile_membership() {
        const ONE: &[ContinuationProfile] = &[profile(26, 2)];
        const PROFILES: &[ContinuationProfile] = &[profile(26, 2), profile(25, 3)];
        assert!(unique_profiles(PROFILES));
        assert!(!unique_profiles(&[profile(26, 2), profile(26, 3)]));
        let row = rows::scoped_eth_block(RV64IM_ALL_XBIGINT).unwrap();
        let foreign = rows::scoped_eth_block_for(RV64IM_ALL_XBIGINT, HashSuite::Keccak256).unwrap();
        for profiles in [ONE, PROFILES] {
            let view = block_view(&row, profiles);
            let chunk = Continuation::Last {
                pc_in: view.program().metadata().entry_pc,
                c: 1,
                r_in: vec![],
                snapshot_in: SnapshotIdentity::new(5, [0; 32], None).unwrap(),
            };
            assert!(matches!(
                view.check_continuation_profile(
                    (26, Some(28)),
                    Some(&chunk),
                    Some(&[16; 8]),
                    2,
                    Some(&row)
                ),
                Err(BinaryJoltVerifierError::ContinuationUncertified)
            ));
            for (registration, trace, ram, exp, n, accepted) in [
                (&row, 26, 28, 16, 2, true),
                (&row, 25, 28, 16, 3, profiles.len() == 2),
                (&row, 26, 28, 16, 3, false),
                (&row, 26, 28, 17, 2, false),
                (&row, 26, 5, 16, 2, false),
                (&foreign, 26, 28, 16, 2, false),
            ] {
                let result = view.check_continuation_profile(
                    (trace, Some(ram)),
                    None,
                    Some(&[exp; 8]),
                    n,
                    Some(registration),
                );
                if accepted {
                    result.unwrap();
                } else {
                    assert!(matches!(
                        result,
                        Err(BinaryJoltVerifierError::ContinuationUncertified)
                    ));
                }
            }
        }
    }
}
