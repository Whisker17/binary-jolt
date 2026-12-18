use super::{error, RetainedFamily, RetainedShape};
use crate::error::BinaryJoltVerifierError;
use crate::key::FamilyEntry;
use crate::stages::link::keccak_port::{KeccakPortShape, PackedPointer};
use crate::statement::{straddle, KeccakPortFamily};
use binary_jolt_arith::family::capacity::{spans, RecordEntries, RecordType};
use binary_jolt_arith::family::pointer::Pointer;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{FamilyKind, Layout};
use jolt_verifier::VerifierError;

pub(super) type CachedKeccakCycle = (Pointer, PackedPointer);
pub(super) type PrecomputedKeccak = (RetainedFamily, KeccakPortFamily, Vec<u32>);

pub(super) fn build_keccak(
    log_T: usize,
    present: &impl RetainedInput,
    layout: &Layout,
    cached_cycle: Option<&CachedKeccakCycle>,
) -> Result<Vec<PrecomputedKeccak>, BinaryJoltVerifierError> {
    let mut out = Vec::new();
    let mut owned_cycle = None;
    let mut base = None;
    for partition in KeccakPartition::ALL {
        let entry = RetainedFamily::Keccak(partition);
        let Some(capacity) = present.capacity(entry)? else {
            continue;
        };
        let (cycle_ptr, cycle_packed) = match cached_cycle {
            Some(pair) => pair,
            None => match &owned_cycle {
                Some(pair) => pair,
                None => owned_cycle.insert(KeccakPortShape::cycle_for_trace(log_T).map_err(error)?),
            },
        };
        let base_packed = match &base {
            Some(b) => b,
            None => base.insert(KeccakPortShape::base_for_layout(layout).map_err(error)?),
        };
        let shape = KeccakPortShape::for_height_with_pointers(
            partition,
            capacity,
            cycle_ptr.clone(),
            cycle_packed.clone(),
            base_packed.clone(),
        )
        .map_err(error)?;
        let exps = shape.exponents();
        out.push((
            entry,
            KeccakPortFamily {
                shape,
                rects: Vec::new(),
            },
            exps,
        ));
    }
    Ok(out)
}

pub(super) fn build_straddles(
    log_T: usize,
    present: &impl RetainedInput,
    layout: &Layout,
) -> Result<Vec<u32>, BinaryJoltVerifierError> {
    let mut out = Vec::new();
    for family in Family::ALL {
        if let Some(capacity) = present.capacity(RetainedFamily::Native(family.kind()))? {
            for segment in straddle::segments((log_T, layout.log_K_ram()), family)? {
                out.extend(spans(capacity).map(|log| segment.log_size(log as u8)));
            }
        }
    }
    Ok(out)
}

pub(crate) trait RetainedInput {
    fn capacity(&self, key: RetainedFamily) -> Result<Option<u64>, VerifierError>;
}

impl RetainedInput for RecordEntries {
    fn capacity(&self, key: RetainedFamily) -> Result<Option<u64>, VerifierError> {
        Ok(match key {
            RetainedFamily::Keccak(partition) => self
                .get(RecordType::Keccak(partition))
                .map(|entry| u64::from(entry.capacity())),
            RetainedFamily::Native(kind) => FamilyKind::from_code(kind)
                .map(|family| self.family_capacity(family))
                .filter(|&capacity| capacity != 0),
        })
    }
}

impl RetainedInput for Vec<(RetainedFamily, u32)> {
    fn capacity(&self, key: RetainedFamily) -> Result<Option<u64>, VerifierError> {
        self.iter()
            .find(|&&(family, _)| family == key)
            .map(|&(_, log)| {
                1u64.checked_shl(log)
                    .ok_or_else(|| error("invalid record exponent"))
            })
            .transpose()
    }
}

impl RetainedShape {
    pub(crate) fn present(
        families: &[FamilyEntry],
        exponents: &[u8],
    ) -> Vec<(RetainedFamily, u32)> {
        let mut exponents = exponents.iter().copied();
        let mut present = Vec::new();
        for entry in families {
            let first = exponents.next();
            if entry.kind == FamilyKind::Keccak.code() {
                let slots = [first, exponents.next()];
                present.extend(KeccakPartition::ALL.into_iter().zip(slots).filter_map(
                    |(partition, slot)| {
                        Some((
                            RetainedFamily::Keccak(partition),
                            u32::from(slot?.checked_sub(1)?),
                        ))
                    },
                ));
            } else if let Some(records) = first.and_then(|byte| byte.checked_sub(1)) {
                present.push((RetainedFamily::Native(entry.kind), u32::from(records)));
            }
        }
        present
    }
}
