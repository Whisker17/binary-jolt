//! Prover defaults are indexed by complete descriptor identity. They never certify a row.

#[cfg(all(test, feature = "test-utils"))]
pub(super) mod generate;
#[cfg(test)]
mod tests;

use super::{
    budget::{candidates, ChunkCensus},
    capacity::CapacityProfile,
    ChunkingError,
};
use binary_jolt_arith::family::capacity::{CapacityError, RecordEntries, RecordType};
use binary_jolt_verifier::{
    admission::descriptor::{rows, DescriptorDigest, RegistrationDescriptor},
    continuation::Role,
    error::BinaryJoltVerifierError,
};
use thiserror::Error;

struct GeneratedProfile {
    digest: DescriptorDigest,
    log_T: u8,
    capacities: [u32; RecordType::COUNT],
}

fn from_vector(capacities: &[u32; RecordType::COUNT]) -> Result<CapacityProfile, CapacityError> {
    CapacityProfile::from_capacities(
        capacities
            .iter()
            .enumerate()
            .filter_map(|(id, &b)| (b != 0).then_some((RecordType::from_id(id as u8)?, b))),
    )
}

include!("run_profiles_generated.rs");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileSource {
    Caller,
    Generated,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunProfile {
    digest: DescriptorDigest,
    log_T: u8,
    profile: CapacityProfile,
    source: ProfileSource,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeclarationRule {
    #[default]
    Trial,
    Profile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declaration {
    Trial,
    Profile,
    OutsideProfile,
    Refused,
}

impl ChunkCensus {
    pub(super) fn from_profile(profile: &CapacityProfile) -> Self {
        let mut shape = Self::default();
        for (ty, n) in profile.iter() {
            match ty {
                RecordType::GfMultiply(i) => shape.calls.gf[usize::from(i)] = n as usize,
                RecordType::CarrylessMultiply(i) => {
                    shape.calls.carryless[usize::from(i)] = n as usize;
                }
                RecordType::Keccak(p) => shape.calls.keccak[p.index()] = n as usize,
                RecordType::StraddleLoad(i) => shape.straddles[usize::from(i)] = n.into(),
                RecordType::StraddleStore(i) => {
                    shape.straddles[RecordType::LOAD_CLASSES + usize::from(i)] = n.into();
                }
                RecordType::M(op) => shape.m[op as usize] = n.into(),
                RecordType::Bigint(f) => shape.bigint[usize::from(f.index())] = n.into(),
            }
        }
        shape
    }
}

impl RunProfile {
    pub fn resolve(
        row: &RegistrationDescriptor,
        log_T: u8,
        caller: Option<CapacityProfile>,
    ) -> Result<Self, ChunkingError> {
        Self::lookup(row, log_T, caller, RUN_PROFILES)
    }

    fn lookup(
        row: &RegistrationDescriptor,
        log_T: u8,
        caller: Option<CapacityProfile>,
        table: &[GeneratedProfile],
    ) -> Result<Self, ChunkingError> {
        let (profile, source) = if let Some(profile) = caller {
            (profile, ProfileSource::Caller)
        } else {
            let missing = ChunkingError::NoRunProfile { log_T };
            let production =
                rows::scoped_eth_block_for(row.fields().configuration, row.hash_suite());
            if production.as_ref().ok() != Some(row) {
                return Err(missing);
            }
            let entry = table
                .iter()
                .find(|entry| entry.log_T == log_T && entry.digest == row.digest())
                .ok_or(missing)?;
            let profile = from_vector(&entry.capacities).map_err(|_| ChunkingError::Dimension)?;
            (profile, ProfileSource::Generated)
        };
        let declared = profile
            .empty_entries()
            .map_err(|_| ChunkingError::Dimension)?;
        if let Err(error) = row.check_capacities(log_T, &declared) {
            let refusal = || {
                EdgeRefusal::Verifier(Box::new(
                    BinaryJoltVerifierError::from(error.clone()).into(),
                ))
            };
            return Err(ChunkingError::ProfileRefused {
                single: refusal(),
                continuation: Some(refusal()),
            });
        }
        Ok(Self {
            digest: row.digest(),
            log_T,
            profile,
            source,
        })
    }

    pub(super) fn matches(&self, row: &RegistrationDescriptor, log_T: u8) -> bool {
        self.log_T == log_T && self.digest == row.digest()
    }

    pub fn source(&self) -> ProfileSource {
        self.source
    }

    pub fn capacities(&self) -> &CapacityProfile {
        &self.profile
    }

    /// The cut has already passed at this profile. Its role, endpoints and exponent
    /// must stay fixed during the one optional admission at the ladder vector.
    pub fn declare(
        &self,
        rule: DeclarationRule,
        trial: impl FnOnce() -> Result<RecordEntries, CapacityError>,
        admits: impl FnOnce(&RecordEntries) -> bool,
    ) -> Result<(CapacityProfile, Declaration), CapacityError> {
        let fallback = |reason| Ok((self.profile.clone(), reason));
        if rule == DeclarationRule::Profile {
            return fallback(Declaration::Profile);
        }
        let entries = trial()?;
        if entries.iter().any(|entry| {
            self.profile
                .capacity(entry.ty())
                .is_none_or(|cap| entry.capacity() > cap)
        }) {
            return fallback(Declaration::OutsideProfile);
        }
        if !admits(&entries) {
            return fallback(Declaration::Refused);
        }
        Ok((CapacityProfile::new(&entries), Declaration::Trial))
    }
}

#[derive(Debug, Error)]
pub enum EdgeRefusal {
    #[error("no permitted RAM exponent")]
    NoExponent,
    #[error("the advised genesis layout exceeds the packed word width")]
    Width,
    #[error("verifier admission refused the edge: {0}")]
    Verifier(#[source] Box<ChunkingError>),
    #[error("prover limit refused the edge: {0}")]
    Local(#[source] Box<ChunkingError>),
}

/// Bit x records whether the role passes at log_K_ram = x.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoleExponents {
    pub single: u64,
    pub first: u64,
    pub middle: u64,
    pub last: u64,
}

#[derive(Default)]
pub(super) struct RoleFailures([Vec<(u8, EdgeRefusal)>; 4]);

pub(super) fn slot(role: Role) -> usize {
    match role {
        Role::Single => 0,
        Role::First => 1,
        Role::Middle => 2,
        Role::Last => 3,
    }
}

impl RoleFailures {
    pub(super) fn take(&mut self, role: Role, permitted: u64) -> EdgeRefusal {
        let failures = &mut self.0[slot(role)];
        let x = permitted.trailing_zeros() as u8;
        if let Some(index) = failures.iter().position(|(at, _)| *at == x) {
            return failures.swap_remove(index).1;
        }
        EdgeRefusal::NoExponent
    }
}

impl RoleExponents {
    pub fn check(
        mask: u64,
        pin: Option<u8>,
        horizon: u32,
        check: impl FnMut(Role, u8) -> Result<(), EdgeRefusal>,
    ) -> Result<Self, ChunkingError> {
        Self::precompute(mask, pin, horizon, check).map(|(sets, _)| sets)
    }

    pub(super) fn precompute(
        mask: u64,
        pin: Option<u8>,
        horizon: u32,
        mut check: impl FnMut(Role, u8) -> Result<(), EdgeRefusal>,
    ) -> Result<(Self, RoleFailures), ChunkingError> {
        if horizon == 0 {
            return Err(ChunkingError::Dimension);
        }
        let mask = mask & pin.map_or(u64::MAX, |x| 1_u64.checked_shl(x.into()).unwrap_or(0));
        let mut failures = RoleFailures::default();
        let mut role_set = |role| {
            let mut accepted = 0;
            for x in candidates(mask, 0) {
                match check(role, x) {
                    Ok(()) => accepted |= 1_u64 << x,
                    Err(error) => failures.0[slot(role)].push((x, error)),
                }
            }
            accepted
        };
        let mut sets = Self {
            single: role_set(Role::Single),
            ..Self::default()
        };
        let continuation = if horizon >= 2 {
            let first = role_set(Role::First);
            let last = role_set(Role::Last);
            if first != 0 && last != 0 {
                sets.first = first;
                sets.last = last;
                if horizon >= 3 {
                    sets.middle = role_set(Role::Middle);
                }
                return Ok((sets, failures));
            }
            Some(if first == 0 { Role::First } else { Role::Last })
        } else {
            None
        };
        if sets.single == 0 {
            return Err(ChunkingError::ProfileRefused {
                single: failures.take(Role::Single, mask),
                continuation: continuation.map(|role| failures.take(role, mask)),
            });
        }
        if continuation == Some(Role::Last) {
            failures.0.swap(slot(Role::First), slot(Role::Last));
        }
        Ok((sets, failures))
    }
}
