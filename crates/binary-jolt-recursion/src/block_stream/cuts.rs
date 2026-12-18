use super::RamPlan;
#[cfg(feature = "test-utils")]
use super::StreamResult;
use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

#[cfg(feature = "test-utils")]
use binary_jolt_arith::{family::capacity::RecordType, keccak::KeccakPartition};
use binary_jolt_prover::continuation::{ChunkingError, PlannedCut};
#[cfg(feature = "test-utils")]
use binary_jolt_prover::{family::FamilyCallCounts, plane::BinaryJoltWitness};
use binary_jolt_verifier::continuation::Role;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(remote = "Role")]
enum CutRole {
    Single,
    First,
    Middle,
    Last,
}

/// A boundary in the original execution, independent of the chunk's proof and predecessor.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ChunkCut {
    pub end_cycle: u64,
    #[serde(with = "CutRole")]
    pub role: Role,
    #[serde(rename = "log_K_ram")]
    pub log_ram: u8,
    /// Raw counts in global ID order, including the flag types.
    #[cfg(feature = "test-utils")]
    #[serde(with = "record_counts")]
    pub counts: [u32; RecordType::COUNT],
}

#[cfg(feature = "test-utils")]
mod record_counts {
    use super::RecordType;
    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(
        counts: &[u32; RecordType::COUNT],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        counts.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[u32; RecordType::COUNT], D::Error> {
        Vec::<u32>::deserialize(deserializer)?
            .try_into()
            .map_err(|_: Vec<u32>| D::Error::custom("invalid record census length"))
    }
}

impl From<PlannedCut> for ChunkCut {
    fn from(cut: PlannedCut) -> Self {
        Self {
            end_cycle: cut.end,
            role: cut.role,
            log_ram: cut.log_K_ram,
            #[cfg(feature = "test-utils")]
            counts: [0; RecordType::COUNT],
        }
    }
}

impl From<&ChunkCut> for PlannedCut {
    fn from(cut: &ChunkCut) -> Self {
        Self {
            end: cut.end_cycle,
            role: cut.role,
            log_K_ram: cut.log_ram,
        }
    }
}

impl RamPlan<'_> {
    pub(super) fn fixed_cuts(self, cuts: &[ChunkCut]) -> Result<Vec<PlannedCut>, CutRefusal> {
        let mismatch = |index| CutRefusal {
            index,
            check: "RAM pin differs from fixed cuts".into(),
        };
        let mut plan = Vec::with_capacity(cuts.len());
        for (index, cut) in cuts.iter().enumerate() {
            let matches = match self {
                Self::Automatic => true,
                Self::Pinned(pin) => cut.log_ram == pin,
                Self::PerChunk(pins) => pins.get(index) == Some(&cut.log_ram),
            };
            if !matches {
                return Err(mismatch(index));
            }
            plan.push(PlannedCut::from(cut));
        }
        if matches!(self, Self::PerChunk(pins) if pins.len() > cuts.len()) {
            return Err(mismatch(cuts.len()));
        }
        Ok(plan)
    }
}

impl ChunkCut {
    #[cfg(feature = "test-utils")]
    pub(super) fn count_flags(&mut self, witness: &BinaryJoltWitness) -> StreamResult<()> {
        let calls = FamilyCallCounts::of_witness(witness);
        let [short, sponge] = calls.keccak;
        for (ty, count) in [
            (RecordType::Keccak(KeccakPartition::Short), short),
            (RecordType::Keccak(KeccakPartition::Sponge), sponge),
        ] {
            self.counts[usize::from(ty.id())] = u32::try_from(count)?;
        }
        Ok(())
    }

    pub(super) fn check_geometry(&self, index: usize, expected: &[Self]) -> Result<(), CutRefusal> {
        let Some(cut) = expected.get(index) else {
            return Err(CutRefusal {
                index,
                check: "unexpected chunk".into(),
            });
        };
        if self.end_cycle != cut.end_cycle {
            return Err(CutRefusal {
                index,
                check: "cutter chose a different end cycle".into(),
            });
        }
        if self.role != cut.role
            || self.role.has_output() != (index + 1 < expected.len())
            || self.log_ram != cut.log_ram
        {
            return Err(CutRefusal {
                index,
                check: "chunk role or RAM exponent".into(),
            });
        }
        Ok(())
    }

    #[cfg(feature = "test-utils")]
    pub(super) fn check_counts(&self, index: usize, expected: &[Self]) -> Result<(), CutRefusal> {
        if expected
            .get(index)
            .is_none_or(|cut| cut.counts != self.counts)
        {
            return Err(CutRefusal {
                index,
                check: "record census".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct CutRefusal {
    pub index: usize,
    pub check: String,
}

impl CutRefusal {
    pub(super) fn from_boundary(
        error: Box<dyn Error + Send + Sync>,
    ) -> Box<dyn Error + Send + Sync> {
        let mut cause: &(dyn Error + 'static) = error.as_ref();
        loop {
            if let Some(ChunkingError::FixedBoundary { chunk, source }) = cause.downcast_ref() {
                return Self {
                    index: *chunk,
                    check: source.to_string(),
                }
                .into();
            }
            let Some(source) = cause.source() else {
                return error;
            };
            cause = source;
        }
    }
}

impl Display for CutRefusal {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "chunk {} failed replay check {}", self.index, self.check)
    }
}

impl Error for CutRefusal {}

#[cfg(all(test, feature = "test-utils"))]
mod tests {
    use super::*;

    // keep: (b) a fixed replay preserves the cutter's index and reason
    #[test]
    fn fixed_cut_refusal() -> StreamResult<()> {
        let source = ChunkingError::FixedLength {
            expected: 23,
            actual: 22,
        };
        let reason = source.to_string();
        let error = ChunkingError::FixedBoundary {
            chunk: 1,
            source: Box::new(source),
        };
        let refusal = CutRefusal::from_boundary(error.into()).downcast::<CutRefusal>()?;
        assert_eq!((refusal.index, refusal.check), (1, reason));
        Ok(())
    }

    // keep: (e) a changed end, terminal position or live count stops replay at the first mismatch
    #[test]
    fn replay_checks_each_boundary_and_count() {
        let control = ChunkCut {
            end_cycle: 47,
            role: Role::Last,
            log_ram: 12,
            counts: [0; RecordType::COUNT],
        };
        let cuts = [
            ChunkCut {
                role: Role::First,
                end_cycle: 24,
                ..control
            },
            control,
        ];
        assert_eq!(ChunkCut::from(PlannedCut::from(&control)), control);
        assert!(RamPlan::Pinned(12).fixed_cuts(&cuts).is_ok());
        assert!(matches!(
            RamPlan::PerChunk(&[12, 13]).fixed_cuts(&cuts),
            Err(CutRefusal { index: 1, .. })
        ));
        let mut observed = control;
        observed.end_cycle += 1;
        assert!(matches!(
            observed.check_geometry(1, &cuts),
            Err(CutRefusal { index: 1, .. })
        ));
        assert!(control.check_geometry(1, &[control; 3]).is_err());
        observed = control;
        observed.counts[0] += 1;
        assert!(observed.check_geometry(1, &cuts).is_ok());
        assert!(matches!(
            observed.check_counts(1, &cuts),
            Err(CutRefusal { index: 1, .. })
        ));
    }
}
