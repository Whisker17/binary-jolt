use super::super::port_events::{port_range, PortEvent};
use super::{AdmissionCutter, ChunkCutter};
use crate::commitment::BitsCommitmentProver;
use crate::continuation::ChunkingError;
use binary_jolt_arith::{
    straddle::{Pair, StraddleCycle},
    Bytecode, BytecodeRow, Configuration, CycleFacts, MemoryCall, Variant, WORD_BYTES,
};
use binary_jolt_isa::Stride;
use binary_jolt_isa::{PortCall, PortCycle};
use binary_jolt_verifier::stages::reduce::ports::{delta_words, result_word};
use common::jolt_device::MemoryLayout;
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct PortQueue {
    pub(super) calls: VecDeque<PortEvent>,
    start: usize,
    pub(super) accepted: usize,
}

impl PortQueue {
    fn queue(
        &mut self,
        calls: &[PortCycle],
        straddles: &[StraddleCycle],
        rows: usize,
    ) -> Result<(), ChunkingError> {
        let minimum = self
            .start
            .checked_add(rows)
            .ok_or(ChunkingError::Dimension)?;
        for event in PortEvent::merge(calls, straddles) {
            if event.adapted_cycle() < minimum
                || self
                    .calls
                    .back()
                    .is_some_and(|prev| prev.adapted_cycle() >= event.adapted_cycle())
            {
                return Err(ChunkingError::Dimension);
            }
            self.calls.push_back(event);
        }
        Ok(())
    }

    pub(super) fn scalar_prefix(
        &self,
        rows: usize,
        available: usize,
    ) -> Result<usize, ChunkingError> {
        let Some(call) = self.calls.get(self.accepted) else {
            return Ok(available);
        };
        let first = self
            .start
            .checked_add(rows)
            .ok_or(ChunkingError::Dimension)?;
        let prefix = call
            .adapted_cycle()
            .checked_sub(first)
            .ok_or(ChunkingError::Dimension)?;
        Ok(prefix.min(available))
    }

    pub(super) fn ram_at(
        &self,
        rows: usize,
        fact: &CycleFacts,
        io: &MemoryLayout,
        bytecode: &Bytecode,
    ) -> Result<PortRam<'_>, ChunkingError> {
        let cycle = self
            .start
            .checked_add(rows)
            .ok_or(ChunkingError::Dimension)?;
        let event = self
            .calls
            .get(self.accepted)
            .filter(|event| event.adapted_cycle() <= cycle);
        PortRam::at(event, cycle, fact, io, bytecode)
    }

    // The unaccepted event keeps the same absolute cycle across the cut.
    pub(super) fn bound_ram(&self, extent: Option<u64>, io: &MemoryLayout) -> PortRam<'_> {
        extent.zip(self.calls.get(self.accepted)).map_or_else(
            PortRam::default,
            |(extent, event)| PortRam {
                event: Some(event),
                extent,
                lowest: io.get_lowest_address(),
            },
        )
    }

    pub(super) fn advance_promoted(&mut self, rows: usize) -> Result<(), ChunkingError> {
        self.start = self
            .start
            .checked_add(rows)
            .ok_or(ChunkingError::Dimension)?;
        self.calls.clear();
        self.accepted = 0;
        Ok(())
    }

    pub(super) fn cut(
        &mut self,
        end: usize,
        terminal: bool,
    ) -> Result<impl Iterator<Item = PortEvent> + '_, ChunkingError> {
        let next = self
            .start
            .checked_add(end)
            .ok_or(ChunkingError::Dimension)?;
        // Insertion keeps cycles strictly increasing, so the cursor's two
        // neighbours determine which events belong to this cut.
        let first_unaccepted = self.calls.get(self.accepted);
        let invalid_prefix = self.accepted.checked_sub(1).is_some_and(|last| {
            self.calls
                .get(last)
                .is_none_or(|call| call.adapted_cycle() >= next)
        });
        if invalid_prefix
            || first_unaccepted.is_some_and(|call| call.adapted_cycle() < next)
            || (terminal && first_unaccepted.is_some())
        {
            return Err(ChunkingError::Dimension);
        }
        let start = std::mem::replace(&mut self.start, next);
        let drain = std::mem::take(&mut self.accepted);
        Ok(self.calls.drain(..drain).map(move |mut call| {
            call.rebase(start);
            call
        }))
    }
}

impl<S: BitsCommitmentProver> ChunkCutter<'_, S> {
    pub(in crate::continuation) fn queued_ports(&self) -> &VecDeque<PortEvent> {
        &self.ports.calls
    }

    /// Queues the port calls for the next batch at absolute adapted cycles.
    pub fn queue_port_calls(&mut self, calls: &[PortCycle]) -> Result<(), ChunkingError> {
        self.queue_ports(calls, &[])
    }

    /// Queues all port events before extending a batch's facts.
    pub fn queue_ports(
        &mut self,
        calls: &[PortCycle],
        straddles: &[StraddleCycle],
    ) -> Result<(), ChunkingError> {
        let rows = self.row_count();
        self.check_open()?;
        if self.ports.queue(calls, straddles, rows).is_err() {
            self.fail();
            return Err(ChunkingError::Dimension);
        }
        Ok(())
    }
}

impl<S: BitsCommitmentProver> AdmissionCutter<'_, S> {
    /// Queues the port calls for the next batch at absolute adapted cycles.
    pub fn queue_port_calls(&mut self, calls: &[PortCycle]) -> Result<(), ChunkingError> {
        self.queue_ports(calls, &[])
    }

    /// Queues all port events before pricing a batch's facts.
    pub fn queue_ports(
        &mut self,
        calls: &[PortCycle],
        straddles: &[StraddleCycle],
    ) -> Result<(), ChunkingError> {
        self.cutter.queue_ports(calls, straddles)
    }
}

#[derive(Clone, Copy, Default)]
pub(in crate::continuation) struct PortRam<'a> {
    event: Option<&'a PortEvent>,
    extent: u64,
    lowest: u64,
}

impl<'a> PortRam<'a> {
    pub(in crate::continuation) fn at(
        event: Option<&'a PortEvent>,
        cycle: usize,
        fact: &CycleFacts,
        io: &MemoryLayout,
        bytecode: &Bytecode,
    ) -> Result<Self, ChunkingError> {
        let straddles = bytecode.straddles(fact);
        let Some(event) = event else {
            if straddles {
                return Err(ChunkingError::MissingStraddle { cycle });
            }
            return Ok(Self::default());
        };
        let invalid = || ChunkingError::PortEvent { cycle };
        let row = bytecode
            .rows()
            .get(fact.bytecode_index as usize)
            .ok_or_else(invalid)?;
        // A port ends on the aligned successor, outside any carried suffix.
        if event.adapted_cycle() != cycle
            || fact.next_pc != row.fall_through_pc
            || !Stride::FULL.is_text_pc(fact.next_pc)
        {
            return Err(invalid());
        }
        let valid = match event {
            PortEvent::Call(call) => !straddles && Self::matches_call(call, fact, row),
            PortEvent::Straddle(event) => {
                straddles && Self::matches_straddle(event, fact, row, io, bytecode.configuration())
            }
        };
        if !valid {
            return Err(invalid());
        }
        Self::source(event, io)
    }

    pub(in crate::continuation) fn source(
        event: &'a PortEvent,
        io: &MemoryLayout,
    ) -> Result<Self, ChunkingError> {
        let extent = event.words().iter().try_fold(0, |extent, words| {
            let (_, end) = port_range(io, words).map_err(|_| ChunkingError::PortEvent {
                cycle: event.adapted_cycle(),
            })?;
            Ok::<_, ChunkingError>(extent.max(end as u64))
        })?;
        Ok(Self {
            event: Some(event),
            extent,
            lowest: io.get_lowest_address(),
        })
    }

    fn matches_call(call: &PortCycle, fact: &CycleFacts, row: &BytecodeRow) -> bool {
        let expected = match row.call {
            Some(MemoryCall::Keccak(flavour)) => PortCall::Keccak(flavour),
            Some(MemoryCall::Bigint(flavour)) => PortCall::Bigint(flavour),
            None => return false,
        };
        call.call == expected && row.variant == Some(Variant::ADVICE) && {
            let mut words = call.ports.iter();
            expected.ports().all(|port| {
                let base_register = match port.base_register {
                    10 => fact.rs1_value,
                    11 => fact.rs2_value,
                    12 => fact.rd_pre_value,
                    _ => return false,
                };
                let address = (port.ram_first_word as u64)
                    .checked_mul(WORD_BYTES)
                    .and_then(|offset| base_register.checked_add(offset));
                words.next().is_some_and(|words| {
                    Some(words.first_address) == address
                        && words.pre_words.len() == port.words
                        && words.xor_deltas.as_ref().map(Vec::len)
                            == port.access.writes().then_some(port.words)
                })
            }) && words.next().is_none()
        }
    }

    fn matches_straddle(
        event: &StraddleCycle,
        fact: &CycleFacts,
        row: &BytecodeRow,
        io: &MemoryLayout,
        configuration: Configuration,
    ) -> bool {
        let Some(kind) = row
            .variant
            .and_then(|variant| variant.line_for(configuration).access)
            .and_then(|access| access.kind)
        else {
            return false;
        };
        let address = fact.rs2_value.wrapping_add(row.imm);
        let offset = address % WORD_BYTES;
        let [low, high] = event.words.pre_words.as_slice() else {
            return false;
        };
        event.pair
            == (Pair {
                kind,
                offset: offset as u8,
            })
            && address / WORD_BYTES == fact.ram_word_index
            && io.remapped_word_address(event.words.first_address).ok() == Some(fact.ram_word_index)
            && fact.ram_pre_value == *low
            && if kind.is_store() {
                fact.ram_post_value == *low
                    && event.words.xor_deltas.as_deref()
                        == Some(&delta_words(event.pair, [*low, *high], fact.rd_pre_value))
            } else {
                event.words.xor_deltas.is_none()
                    && (row.rd == 0 || result_word(event.pair, [*low, *high]) == fact.rd_post_value)
            }
    }

    pub(in crate::continuation) fn extent(self) -> u64 {
        self.extent
    }

    pub(super) fn bound_extent(self) -> Option<u64> {
        self.event.map(|_| self.extent)
    }

    pub(super) fn has_event(self) -> bool {
        self.event.is_some()
    }

    pub(in crate::continuation) fn straddle(self) -> Option<Pair> {
        match self.event {
            Some(PortEvent::Straddle(straddle)) => Some(straddle.pair),
            Some(PortEvent::Call(_)) | None => None,
        }
    }

    pub(in crate::continuation) fn deltas(self) -> impl Iterator<Item = (u64, i64)> + 'a {
        self.lanes().filter_map(|(word, old, delta)| {
            delta.map(|delta| (word, i64::from(old ^ delta != 0) - i64::from(old != 0)))
        })
    }

    pub(in crate::continuation) fn lanes(
        self,
    ) -> impl Iterator<Item = (u64, u64, Option<u64>)> + 'a {
        self.event.into_iter().flat_map(move |event| {
            event.words().iter().flat_map(move |words| {
                let base = (words.first_address - self.lowest) / WORD_BYTES;
                words.pre_words.iter().enumerate().map(move |(lane, &old)| {
                    let delta = words
                        .xor_deltas
                        .as_ref()
                        .and_then(|deltas| deltas.get(lane))
                        .copied();
                    (base + lane as u64, old, delta)
                })
            })
        })
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the generated event sequence is ordered"
)]
mod tests {
    use super::PortQueue;
    use binary_jolt_isa::{KeccakCall, PortCall, PortCycle};

    // keep: (c) every cursor and cut agree with the count of events strictly before the cut.
    #[test]
    fn port_cut_uses_ordered_event_cycles() {
        const CYCLES: usize = 10;
        for mask in 0..(1 << CYCLES) {
            let calls: Vec<_> = (0..CYCLES)
                .filter(|cycle| mask & (1 << cycle) != 0)
                .map(|cycle| PortCycle {
                    cycle,
                    call: PortCall::Keccak(KeccakCall::KeccakF),
                    ports: Vec::new(),
                })
                .collect();
            for end in 0..=CYCLES {
                let before = calls.iter().filter(|call| call.cycle < end).count();
                for accepted in 0..=calls.len() + 1 {
                    for terminal in [false, true] {
                        let mut queue = PortQueue::default();
                        queue.queue(&calls, &[], 0).unwrap();
                        queue.accepted = accepted;

                        let expected = accepted == before && (!terminal || before == calls.len());
                        assert_eq!(
                            queue.cut(end, terminal).is_ok(),
                            expected,
                            "port boundary {end}, mask {mask}, cursor {accepted}, terminal {terminal}"
                        );
                    }
                }
            }
        }
    }
}
