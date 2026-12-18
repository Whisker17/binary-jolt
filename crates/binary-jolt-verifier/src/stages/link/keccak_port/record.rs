//! Keccak records from port facts (the Keccak port-call ABI and record in
//! `docs/book/src/04-families.md`).

use super::shape::ram_widths;
use super::{KeccakPortError, KeccakPortShape};
use binary_jolt_arith::records::{KeccakRecord, KeccakRecordError};
use binary_jolt_arith::{Layout, WORD_BYTES};
use binary_jolt_isa::{PortCall, PortCycle};

/// The checkpoint, write increment, flags and pointers committed for a call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakPortRecord {
    /// `S_12`, `S_0` after rounds 0–11.
    pub s12: [u64; 32],
    /// One-hot at the live flavour's index; all clear on padding.
    pub flags: [bool; 2],
    pub cycle: usize,
    /// Each port's RAM word index; zero on an unused port.
    pub bases: [usize; 3],
    /// The written port’s deltas in ABI lane order.
    pub increment: [u64; 25],
}

impl KeccakPortRecord {
    pub(super) const fn dead() -> Self {
        Self::with_bases(&KeccakRecord::DEAD, [0; 3], [false; 2])
    }

    const fn with_bases(record: &KeccakRecord, bases: [usize; 3], flags: [bool; 2]) -> Self {
        Self {
            s12: record.s12,
            flags,
            cycle: record.cycle,
            bases,
            increment: record.increment,
        }
    }

    /// Packs `(cycle, flags)` into the Keccak header word: bits `0..30` hold `cycle`,
    /// bit 30 marks flavour 0 (`flags[0]`), and bit 31 marks flavour 1 (`flags[1]`).
    /// Returns `None` on padding/malformed flags or cycles `>= 2^30`.
    pub fn header_cycle_flags(&self) -> Option<u32> {
        if self.flags[0] == self.flags[1] || self.cycle >= (1usize << 30) {
            return None;
        }
        let flag_bit = 1u32 << (30 + u32::from(self.flags[1]));
        Some(flag_bit | (self.cycle as u32))
    }

    /// Places an execution record's cycle and port addresses in the proof domains.
    pub fn place(
        record: &KeccakRecord,
        shape: &KeccakPortShape,
        layout: &Layout,
    ) -> Result<Self, KeccakPortError> {
        shape.check_layout(layout)?;
        let flavour = record.flavour().ok_or(KeccakRecordError::NotKeccak)?;
        let cycle = record.cycle;
        shape
            .cycle_pointer()
            .check(cycle as u64)
            .map_err(|_| KeccakPortError::Cycle { cycle })?;
        let ram_bits = u32::try_from(layout.log_K_ram()).ok();
        let mut bases = [0; 3];
        for (port, ((slot, abi), address)) in bases
            .iter_mut()
            .zip(PortCall::Keccak(flavour).ports())
            .zip(record.first_addresses)
            .enumerate()
        {
            *slot = address
                .checked_sub(layout.lowest_address())
                .filter(|offset| offset.is_multiple_of(WORD_BYTES))
                .map(|offset| offset / WORD_BYTES)
                .filter(|&base| {
                    (abi.words as u64)
                        .checked_sub(1)
                        .and_then(|span| base.checked_add(span))
                        .zip(ram_bits)
                        .and_then(|(last, bits)| last.checked_shr(bits))
                        == Some(0)
                })
                .and_then(|base| usize::try_from(base).ok())
                .ok_or(KeccakPortError::Base { port })?;
        }
        let flags = shape.partition().flavours().map(|call| call == flavour);
        if !flags.into_iter().any(|flag| flag) {
            return Err(KeccakRecordError::NotKeccak.into());
        }
        Ok(Self::with_bases(record, bases, flags))
    }
}

impl KeccakPortShape {
    pub fn check_layout(&self, layout: &Layout) -> Result<(), KeccakPortError> {
        if !ram_widths(layout).eq(self.base_widths().iter().copied())
            || layout.log_K_ram() != self.base_layout().bits()
        {
            return Err(KeccakPortError::RamLayout {
                shape: self.base_widths().to_vec(),
                layout: ram_widths(layout).collect(),
            });
        }
        Ok(())
    }

    /// Reserves the record array after checking the prover host's capacity.
    pub fn allocate_records(&self) -> Result<Vec<KeccakPortRecord>, KeccakPortError> {
        let error = KeccakPortError::RecordAllocation {
            records: self.record_bits(),
        };
        let capacity = usize::try_from(self.capacity()).map_err(|_| error.clone())?;
        let mut records = Vec::new();
        records.try_reserve_exact(capacity).map_err(|_| error)?;
        Ok(records)
    }

    /// Records in cycle order, padded to the declared capacity with the dead record.
    pub fn records(
        &self,
        calls: &[PortCycle],
        layout: &Layout,
    ) -> Result<Vec<KeccakPortRecord>, KeccakPortError> {
        let capacity =
            usize::try_from(self.capacity()).map_err(|_| KeccakPortError::RecordAllocation {
                records: self.record_bits(),
            })?;
        if calls.len() > capacity {
            return Err(KeccakPortError::Excess {
                calls: calls.len(),
                records: capacity,
            });
        }
        if let Some(call) = (calls.iter().zip(calls.iter().skip(1)))
            .position(|(earlier, later)| earlier.cycle >= later.cycle)
        {
            return Err(KeccakPortError::Unordered { call: call + 1 });
        }
        let mut records = self.allocate_records()?;
        for call in calls {
            self.check_layout(layout)?;
            let record = KeccakRecord::from_cycle(call)?;
            records.push(KeccakPortRecord::place(&record, self, layout)?);
        }
        records.resize(capacity, self.dead().clone());
        Ok(records)
    }
}
