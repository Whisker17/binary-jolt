//! Prover-only policy for converting the unpadded census to declared capacities.

use super::budget::ChunkCensus;
use binary_jolt_arith::family::capacity::{
    check_capacity, ladder_k, CapacityError, RecordEntries, RecordEntry, RecordType,
};
use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CapacityRule {
    #[default]
    Ladder,
    #[cfg(feature = "test-utils")]
    LadderK { k: u8 },
    #[cfg(feature = "test-utils")]
    Exact,
}

impl CapacityRule {
    pub(super) fn round(self, count: u32) -> Result<u32, CapacityError> {
        match self {
            Self::Ladder => ladder_k(2, count),
            #[cfg(feature = "test-utils")]
            Self::LadderK { k } => ladder_k(k, count),
            #[cfg(feature = "test-utils")]
            Self::Exact => Ok(count),
        }
    }
}

/// A pinned shape contains no live counts. Each chunk binds its own census.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapacityProfile(Box<[Option<NonZeroU32>; RecordType::COUNT]>);

impl Default for CapacityProfile {
    fn default() -> Self {
        Self(Box::new([None; RecordType::COUNT]))
    }
}

impl CapacityProfile {
    pub fn new(entries: &RecordEntries) -> Self {
        let mut profile = Self::default();
        for entry in entries {
            profile.0[usize::from(entry.ty().id())] = NonZeroU32::new(entry.capacity());
        }
        profile
    }

    pub(super) fn for_chunk(census: &ChunkCensus) -> Result<Self, CapacityError> {
        let policy = CapacityPolicy::default();
        let entries =
            census
                .calls
                .declarations(&census.m, &census.bigint, &census.straddles, |ty, n| {
                    policy.capacity(ty, n)
                })?;
        Self::from_capacities(entries.map(|entry| (entry.ty(), entry.capacity())))
    }

    pub fn from_capacities(
        entries: impl IntoIterator<Item = (RecordType, u32)>,
    ) -> Result<Self, CapacityError> {
        let mut profile = Self::default();
        for (ty, capacity) in entries {
            let value = NonZeroU32::new(capacity).ok_or(CapacityError::Zero)?;
            if profile
                .0
                .get_mut(usize::from(ty.id()))
                .ok_or(CapacityError::InvalidGeometry)?
                .replace(value)
                .is_some()
            {
                return Err(CapacityError::Order);
            }
        }
        Ok(profile)
    }

    pub(super) fn empty_entries(&self) -> Result<RecordEntries, CapacityError> {
        let mut entries = [None; RecordType::COUNT];
        for (slot, (ty, capacity)) in entries.iter_mut().zip(self.iter()) {
            *slot = Some(RecordEntry::new(ty, capacity, ty.has_count().then_some(0))?);
        }
        RecordEntries::new(entries.into_iter().flatten())
    }

    pub fn capacity(&self, ty: RecordType) -> Option<u32> {
        self.0
            .get(usize::from(ty.id()))
            .copied()
            .flatten()
            .map(NonZeroU32::get)
    }

    pub fn iter(&self) -> impl Iterator<Item = (RecordType, u32)> + '_ {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(id, value)| Some((RecordType::from_id(id as u8)?, (*value)?.get())))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapacityPolicy {
    Rule(CapacityRule),
    Profile(CapacityProfile),
}

impl Default for CapacityPolicy {
    fn default() -> Self {
        Self::Rule(CapacityRule::default())
    }
}

impl CapacityPolicy {
    /// Flag counts stay off wire, but the prover still checks them against the profile.
    pub fn capacity(
        &self,
        ty: RecordType,
        count: u32,
    ) -> Result<Option<NonZeroU32>, CapacityError> {
        let capacity = match self {
            Self::Rule(rule) => rule.round(count)?,
            Self::Profile(profile) => match profile.capacity(ty) {
                Some(b) => {
                    check_capacity(b, count)?;
                    b
                }
                None if count == 0 => return Ok(None),
                None => return Err(CapacityError::ShapeMismatch),
            },
        };
        Ok(NonZeroU32::new(capacity))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::keccak::KeccakPartition;

    // keep: (e) pinned profiles preserve dead classes and refuse missing or overfull types
    #[test]
    fn pinned_census() -> Result<(), CapacityError> {
        let mul = RecordType::M(MOpcode::MUL);
        let short = RecordType::Keccak(KeccakPartition::Short);
        let profile = CapacityProfile::from_capacities([(short, 18)])?;
        let policy = CapacityPolicy::Profile(profile);
        assert!(policy.capacity(mul, 1).is_err());
        assert!(policy.capacity(short, 19).is_err());
        assert_eq!(policy.capacity(short, 0)?, NonZeroU32::new(18));
        Ok(())
    }

    // keep: (a) the same ladder applies to flag and integer records in every role
    #[test]
    fn census_policy() -> Result<(), CapacityError> {
        for ty in [
            RecordType::M(MOpcode::MUL),
            RecordType::Keccak(KeccakPartition::Short),
        ] {
            for (c, b) in [
                (0, 0),
                (1, 1),
                (3, 4),
                (9, 10),
                (18, 20),
                (28, 28),
                (29, 32),
            ] {
                assert_eq!(
                    CapacityPolicy::default().capacity(ty, c)?,
                    NonZeroU32::new(b)
                );
                #[cfg(feature = "test-utils")]
                assert_eq!(
                    CapacityPolicy::Rule(CapacityRule::Exact).capacity(ty, c)?,
                    NonZeroU32::new(c)
                );
            }
        }
        Ok(())
    }
}
