//! RAM port events of a trace's port calls and fused Zicclsm straddles.

use super::budget::RecordOffsets;
use super::ChunkingError;
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::{Family, StraddleCycle};
use binary_jolt_arith::WORD_BYTES;
use binary_jolt_isa::{PortCall, PortCycle, PortWords};
use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortId, RamPortWord};
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use common::jolt_device::MemoryLayout;
use std::collections::BTreeMap;

#[derive(Clone)]
pub(super) enum PortEvent {
    Call(PortCycle),
    Straddle(StraddleCycle),
}

impl PortEvent {
    pub(super) fn merge<'a>(
        calls: &'a [PortCycle],
        straddles: &'a [StraddleCycle],
    ) -> impl Iterator<Item = Self> + 'a {
        let mut calls = calls.iter().peekable();
        let mut straddles = straddles.iter().peekable();
        std::iter::from_fn(move || match (calls.peek(), straddles.peek()) {
            (Some(call), Some(straddle)) if call.cycle >= straddle.cycle => {
                straddles.next().cloned().map(Self::Straddle)
            }
            (Some(_), _) => calls.next().cloned().map(Self::Call),
            (None, _) => straddles.next().cloned().map(Self::Straddle),
        })
    }

    pub(super) fn into_call(self) -> Option<PortCycle> {
        match self {
            Self::Call(call) => Some(call),
            Self::Straddle(_) => None,
        }
    }

    pub(super) fn adapted_cycle(&self) -> usize {
        match self {
            Self::Call(call) => call.cycle,
            Self::Straddle(straddle) => straddle.cycle,
        }
    }

    pub(super) fn rebase(&mut self, start: usize) {
        match self {
            Self::Call(call) => call.cycle -= start,
            Self::Straddle(straddle) => straddle.cycle -= start,
        }
    }

    pub(super) fn words(&self) -> &[PortWords] {
        match self {
            Self::Call(call) => &call.ports,
            Self::Straddle(straddle) => std::slice::from_ref(&straddle.words),
        }
    }

    fn family(&self) -> usize {
        match self {
            Self::Call(call) => RamPortPlan::family(call.call),
            Self::Straddle(straddle) => straddle_family(straddle).ram_port_id(),
        }
    }

    pub(super) fn group(&self) -> (usize, usize, &[PortWords]) {
        (self.adapted_cycle(), self.family(), self.words())
    }
}

/// Appends the RAM port words of a single port call during parallel expansion.
pub(super) fn append_call_words(
    call: &PortCycle,
    io: &MemoryLayout,
    offsets: &mut RecordOffsets,
    events: &mut Vec<RamPortWord>,
) -> Result<(), ChunkingError> {
    let ordinal = match call.call {
        PortCall::Keccak(call) => {
            &mut offsets.keccak_by_partition[KeccakPartition::of(call).index()]
        }
        PortCall::Bigint(flavour) => &mut offsets.bigint_by_flavour[usize::from(flavour.index())],
    };
    let record = *ordinal;
    *ordinal = ordinal.checked_add(1).ok_or(ChunkingError::Dimension)?;
    let family = RamPortPlan::family(call.call);
    for (port, words) in call.ports.iter().enumerate() {
        let (base, _) = port_range(io, words)?;
        events.extend(port_word_events(family, record, port, base, words));
    }
    Ok(())
}

/// Appends the two RAM port words of a fused straddle without heap allocation.
#[inline]
pub(super) fn append_straddle_words(
    is_store: bool,
    first_address: u64,
    pre: [u64; 2],
    deltas: Option<[u64; 2]>,
    io: &MemoryLayout,
    offsets: &mut RecordOffsets,
    events: &mut Vec<RamPortWord>,
) -> Result<(), ChunkingError> {
    if !first_address.is_multiple_of(WORD_BYTES) || first_address.checked_add(WORD_BYTES).is_none()
    {
        return Err(ChunkingError::Dimension);
    }
    let base = io
        .remapped_word_address(first_address)
        .map_err(BinaryJoltProverError::from)?;
    let base = usize::try_from(base).map_err(|_| ChunkingError::Dimension)?;
    let _ = base.checked_add(2).ok_or(ChunkingError::Dimension)?;
    let straddle_family = if is_store {
        Family::StraddleStore
    } else {
        Family::StraddleLoad
    };
    let ordinal = &mut offsets.straddles[straddle_family as usize];
    let record = *ordinal;
    *ordinal = ordinal.checked_add(1).ok_or(ChunkingError::Dimension)?;
    let family = straddle_family.ram_port_id();
    for lane in 0..2 {
        let access = match deltas {
            Some(d) => RamPortAccess::Write {
                old: Some(pre[lane]),
                delta: d[lane],
            },
            None => RamPortAccess::Read {
                old: Some(pre[lane]),
            },
        };
        events.push(RamPortWord {
            id: RamPortId {
                family,
                record,
                port: 0,
                lane,
            },
            address: base + lane,
            access,
        });
    }
    Ok(())
}

pub(super) fn straddle_family(straddle: &StraddleCycle) -> Family {
    if straddle.pair.kind.is_store() {
        Family::StraddleStore
    } else {
        Family::StraddleLoad
    }
}

/// The RAM port words of `calls` with their families: port calls by
/// `RamPortPlan::family`, fused straddles at `256 * kind`.
pub(crate) fn port_families<'a>(
    calls: &'a [PortCycle],
    straddles: &'a [StraddleCycle],
) -> Vec<(usize, usize, &'a [PortWords])> {
    let calls = calls
        .iter()
        .map(|call| (call.cycle, RamPortPlan::family(call.call), &call.ports[..]));
    let straddles = straddles.iter().map(|straddle| {
        let family = straddle_family(straddle).ram_port_id();
        (
            straddle.cycle,
            family,
            std::slice::from_ref(&straddle.words),
        )
    });
    let mut all: Vec<_> = calls.chain(straddles).collect();
    if !all.is_sorted_by_key(|&(cycle, _, _)| cycle) {
        all.sort_by_key(|&(cycle, _, _)| cycle);
    }
    all
}

/// The RAM port words of `calls`, given as `(cycle, family, ports)` in cycle
/// order, at cycles relative to `start`, with the exclusive end of their
/// remapped words. Each family numbers its records from 0 in cycle order.
pub(crate) fn port_events<'a>(
    io: &MemoryLayout,
    start: usize,
    calls: Vec<(usize, usize, &'a [PortWords])>,
) -> Result<(u64, impl Iterator<Item = (usize, RamPortWord)> + use<'a>), ChunkingError> {
    let mut ranges = Vec::new();
    let mut words_end = 0;
    let mut records = BTreeMap::<usize, usize>::new();
    for (cycle, family, ports) in calls {
        let Some(cycle) = cycle.checked_sub(start) else {
            return Err(ChunkingError::Dimension);
        };
        let ordinal = records.entry(family).or_default();
        let record = *ordinal;
        *ordinal = ordinal.checked_add(1).ok_or(ChunkingError::Dimension)?;
        for (port, words) in ports.iter().enumerate() {
            let (base, end) = port_range(io, words)?;
            words_end = words_end.max(end as u64);
            ranges.push((cycle, family, record, port, base, words));
        }
    }
    let events = ranges
        .into_iter()
        .flat_map(|(cycle, family, record, port, base, words)| {
            port_word_events(family, record, port, base, words).map(move |word| (cycle, word))
        });
    Ok((words_end, events))
}

pub fn port_word_events(
    family: usize,
    record: usize,
    port: usize,
    base: usize,
    words: &PortWords,
) -> impl Iterator<Item = RamPortWord> + '_ {
    words.pre_words.iter().enumerate().map(move |(lane, &old)| {
        let delta = words
            .xor_deltas
            .as_ref()
            .and_then(|deltas| deltas.get(lane));
        let access = match delta {
            Some(&delta) => RamPortAccess::Write {
                old: Some(old),
                delta,
            },
            None => RamPortAccess::Read { old: Some(old) },
        };
        RamPortWord {
            id: RamPortId {
                family,
                record,
                port,
                lane,
            },
            address: base + lane,
            access,
        }
    })
}

pub(super) fn port_range(
    io: &MemoryLayout,
    words: &PortWords,
) -> Result<(usize, usize), ChunkingError> {
    let last = words
        .pre_words
        .len()
        .checked_sub(1)
        .and_then(|lane| u64::try_from(lane).ok())
        .and_then(|lane| lane.checked_mul(WORD_BYTES))
        .and_then(|offset| words.first_address.checked_add(offset));
    if !words.first_address.is_multiple_of(WORD_BYTES) || last.is_none() {
        return Err(ChunkingError::Dimension);
    }
    let base = io
        .remapped_word_address(words.first_address)
        .map_err(BinaryJoltProverError::from)?;
    let base = usize::try_from(base).map_err(|_| ChunkingError::Dimension)?;
    let end = base
        .checked_add(words.pre_words.len())
        .ok_or(ChunkingError::Dimension)?;
    if words
        .xor_deltas
        .as_ref()
        .is_some_and(|deltas| deltas.len() != words.pre_words.len())
    {
        return Err(ChunkingError::Dimension);
    }
    Ok((base, end))
}
