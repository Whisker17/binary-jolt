use binary_jolt_arith::{straddle::Family, WORD_BYTES};
use binary_jolt_isa::PortWords;
use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortId, RamPortWord};
use common::jolt_device::MemoryLayout;

use super::ChunkingError;
use crate::error::BinaryJoltProverError;

/// A fused Zicclsm straddle at adapted `cycle`: one scalar access's aligned low
/// and high words, from the low word's byte address, with write deltas exactly
/// for `Family::StraddleStore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StraddlePort {
    pub cycle: usize,
    pub family: Family,
    pub words: PortWords,
}

/// Merges one chunk's straddles, which start at absolute cycle `start`, into
/// its call events in cycle order, and returns the exclusive word extent of
/// their accesses. Each family numbers its records from 0 within the chunk;
/// a record is port 0 of family `256 * kind`, with lanes 0 and 1.
pub(super) fn merge(
    calls: impl Iterator<Item = (usize, RamPortWord)>,
    straddles: &[StraddlePort],
    io: &MemoryLayout,
    start: usize,
) -> Result<(Vec<(usize, RamPortWord)>, u64), ChunkingError> {
    let mut events: Vec<_> = calls.collect();
    let (mut loads, mut stores, mut extent) = (0, 0, 0);
    for StraddlePort {
        cycle,
        family,
        words,
    } in straddles
    {
        let (record, store) = match family {
            Family::StraddleLoad => (&mut loads, false),
            Family::StraddleStore => (&mut stores, true),
        };
        let deltas = match (&words.pre_words[..], words.xor_deltas.as_deref()) {
            ([_, _], None) if !store => [None; 2],
            ([_, _], Some(&[low, high])) if store => [Some(low), Some(high)],
            _ => return Err(ChunkingError::Dimension),
        };
        if !words.first_address.is_multiple_of(WORD_BYTES) {
            return Err(ChunkingError::Dimension);
        }
        let cycle = cycle.checked_sub(start).ok_or(ChunkingError::Dimension)?;
        let base = io
            .remapped_word_address(words.first_address)
            .map_err(BinaryJoltProverError::from)?;
        extent = extent.max(base.checked_add(2).ok_or(ChunkingError::Dimension)?);
        let base = usize::try_from(base).map_err(|_| ChunkingError::Dimension)?;
        for (lane, (&old, delta)) in words.pre_words.iter().zip(deltas).enumerate() {
            let access = match delta {
                Some(delta) => RamPortAccess::Write {
                    old: Some(old),
                    delta,
                },
                None => RamPortAccess::Read { old: Some(old) },
            };
            let id = RamPortId {
                family: family.ram_port_id(),
                record: *record,
                port: 0,
                lane,
            };
            events.push((
                cycle,
                RamPortWord {
                    id,
                    address: base + lane,
                    access,
                },
            ));
        }
        *record += 1;
    }
    events.sort_by_key(|&(cycle, _)| cycle);
    Ok((events, extent))
}
