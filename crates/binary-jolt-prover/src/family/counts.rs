use super::*;
use crate::continuation::capacity::CapacityPolicy;
use binary_jolt_arith::family::capacity::{CapacityError, RecordEntries, RecordEntry};
use binary_jolt_arith::{keccak::KeccakPartition, FamilyKind};
use binary_jolt_kernels::memory::ports::RamPortError;
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_verifier::bitz::piop::RecordCounts;
use jolt_field::{One, F128};
use jolt_kernels::KernelError;
use std::num::NonZeroU32;

impl FamilyWitness {
    pub(crate) fn straddle_counts(&self) -> Result<[CycleSupport; 2], KernelError<F128>> {
        let [load, store] = &self.straddles;
        let [load_reads, store_reads] = &self.straddle_reads;
        Ok([
            count_records(load.iter(), load_reads)?,
            count_records(store.iter(), store_reads)?,
        ])
    }
}

/// Scatter the rank-ordered pointers back to replay order so the cycle
/// support can coalesce them in linear time, even across interleaved classes.
fn count_records<'a>(
    records: impl ExactSizeIterator<Item = &'a PortRecord>,
    reads: &[StraddleRead],
) -> Result<CycleSupport, KernelError<F128>> {
    let shape = || KernelError::backend(RamPortError::Shape);
    if records.len() != reads.len() {
        return Err(shape());
    }
    let mut entries = vec![(0, F128::default()); reads.len()];
    for (record, read) in records.zip(reads) {
        let entry = entries.get_mut(read.ordinal).ok_or_else(shape)?;
        if entry.1 != F128::default() || record.flavour.is_none() {
            return Err(shape());
        }
        *entry = (record.cycle, F128::one());
    }
    CycleSupport::from_entries(entries).map_err(KernelError::backend)
}

pub fn exponents(calls: &TraceCalls, families: &[FamilyEntry]) -> Vec<u8> {
    exponents_from_counts(calls.counts(), families)
}

pub(super) fn binary_counts(positions: &[(usize, u8)]) -> [usize; RecordType::BINARY_CLASSES] {
    let mut counts = [0; RecordType::BINARY_CLASSES];
    for &(_, class) in positions {
        counts[usize::from(class)] += 1;
    }
    counts
}

impl TraceCalls {
    /// Reports family counts from the chunk's scan and replayed call rows.
    #[cfg(feature = "test-utils")]
    pub fn into_counts(
        self,
        witness: &BinaryJoltWitness,
    ) -> Result<FamilyCallCounts, BinaryJoltProverError> {
        let mut counts = self.counts();
        counts.m = witness.integer_records().map_or(0, |records| records.len());
        if witness.layout().configuration().port_calls() {
            if let Some(calls) = witness.view().precompile_cycles() {
                counts.keccak = witness_keccak_counts(witness);
                counts.bigint = calls.bigint_calls().len();
            }
        }
        Ok(counts)
    }

    pub(crate) fn counts(&self) -> FamilyCallCounts {
        let mut keccak = [0; 2];
        for &(_, call) in &self.keccak_calls {
            keccak[KeccakPartition::of(call).index()] += 1;
        }
        FamilyCallCounts {
            m: 0,
            gf: self.gf,
            carryless: self.carryless,
            keccak,
            bigint: self.bigint_calls,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FamilyCallCounts {
    pub m: usize,
    pub gf: [usize; RecordType::BINARY_CLASSES],
    pub carryless: [usize; RecordType::BINARY_CLASSES],
    pub keccak: [usize; 2],
    pub bigint: usize,
}

impl FamilyCallCounts {
    /// Use the per-class integer census, never the aggregate diagnostic counters.
    pub fn declare(
        &self,
        m: &RecordCounts,
        bigint: &BigintCounts,
        straddles: &[u64; RecordType::STRADDLE_CLASSES],
        policy: &CapacityPolicy,
    ) -> Result<RecordEntries, CapacityError> {
        RecordEntries::new(self.declarations(m, bigint, straddles, |ty, n| policy.capacity(ty, n))?)
    }

    pub(crate) fn declarations<F>(
        &self,
        m: &RecordCounts,
        bigint: &BigintCounts,
        straddles: &[u64; RecordType::STRADDLE_CLASSES],
        capacity: F,
    ) -> Result<impl Iterator<Item = RecordEntry> + use<F>, CapacityError>
    where
        F: Fn(RecordType, u32) -> Result<Option<NonZeroU32>, CapacityError>,
    {
        let mut entries = [None; RecordType::COUNT];
        for (id, entry) in entries.iter_mut().enumerate() {
            let ty = RecordType::from_id(id as u8).ok_or(CapacityError::ShapeMismatch)?;
            let count = match ty {
                RecordType::GfMultiply(i) => self.gf[usize::from(i)] as u64,
                RecordType::Keccak(partition) => self.keccak[partition.index()] as u64,
                RecordType::CarrylessMultiply(i) => self.carryless[usize::from(i)] as u64,
                RecordType::StraddleLoad(_) | RecordType::StraddleStore(_) => {
                    straddles[ty.straddle_index().ok_or(CapacityError::InvalidGeometry)?]
                }
                RecordType::M(opcode) => m[opcode as usize],
                RecordType::Bigint(flavour) => bigint[usize::from(flavour.index())],
            };
            let count = u32::try_from(count).map_err(|_| CapacityError::Overflow)?;
            if let Some(b) = capacity(ty, count)? {
                *entry = Some(RecordEntry::new(
                    ty,
                    b.get(),
                    ty.has_count().then_some(count),
                )?);
            }
        }
        Ok(entries.into_iter().flatten())
    }
}

#[cfg(feature = "test-utils")]
impl FamilyCallCounts {
    /// Reports the record counts retained during witness replay.
    pub fn of_witness(witness: &BinaryJoltWitness) -> Self {
        let mut counts = Self {
            m: witness.integer_records().map_or(0, |records| records.len()),
            ..Self::default()
        };
        if let Some(calls) = witness.view().precompile_cycles() {
            counts.gf = binary_counts(calls.gf());
            counts.carryless = binary_counts(calls.carryless());
            counts.keccak = witness_keccak_counts(witness);
            counts.bigint = calls.bigint_calls().len();
        }
        counts
    }
}

#[cfg(feature = "test-utils")]
fn witness_keccak_counts(witness: &BinaryJoltWitness) -> [usize; 2] {
    let mut counts = [0; 2];
    for port in witness.port_calls() {
        if let PortCall::Keccak(call) = port.call {
            counts[KeccakPartition::of(call).index()] += 1;
        }
    }
    counts
}

/// Exponent-only layouts declare the integer classes separately.
pub fn exponents_from_counts(counts: FamilyCallCounts, families: &[FamilyEntry]) -> Vec<u8> {
    FamilyEntry::exponent_slots(families)
        .map(|(entry, slot)| {
            let Some(kind) = FamilyKind::from_code(entry.kind) else {
                return 0;
            };
            let count = match kind {
                FamilyKind::GfMultiply => counts.gf.iter().sum(),
                FamilyKind::Keccak => counts.keccak[slot],
                FamilyKind::CarrylessMultiply => counts.carryless.iter().sum(),
                FamilyKind::IntegerM
                | FamilyKind::Bigint
                | FamilyKind::Rmw
                | FamilyKind::Trap
                | FamilyKind::StraddleLoad
                | FamilyKind::StraddleStore => 0,
            };
            kind.spec().records.size_byte(count)
        })
        .collect()
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;
