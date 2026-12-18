//! Bounded device storage for chronological, grouped RAM scans.
use super::{address::PARTIAL_STRIDE, MAX_BLOCKS};
use crate::error::{CudaError, GeometryError, RamRequestError};

const PARTIAL_ENTRIES: usize = PARTIAL_STRIDE * MAX_BLOCKS;

/// Entries of one split-equality pair over the variables of `cycles` cycles, a
/// power of two: both halves.
pub(crate) fn equality_entries(cycles: usize) -> usize {
    let t = cycles.trailing_zeros();
    (1 << (t / 2)) + (1 << t.div_ceil(2))
}

pub(crate) const PHASE_BITS: usize = 10;
pub(crate) const ADDRESS_BITS: usize = 31;
pub(crate) const BLOCK_ENTRIES: usize = 4096;
pub(crate) const PHASE_CELLS: usize = 1 << PHASE_BITS;
/// Protected word intervals a read check admits: `ProtectedWords` merges at
/// most five regions (code, canary, input and both advice capacities).
pub(crate) const PROTECTED_RANGES: usize = 5;
/// The protection controls after the split tables: gamma (the hand-off weight
/// at the start of cycle rounds), then a `(high, gamma * low)` pair per interval bound.
const PROTECTION_FIELDS: usize = 1 + 4 * PROTECTED_RANGES;
/// A packed address round can leave up to three checkpoint challenges for the next scan.
pub(super) const CHECKPOINT_BINDS: usize = 3;
pub(super) const NATIVE_EXTRACT_ENTRIES: usize = 4;
pub(super) const PORT_CYCLE_REPLY: usize = 10;

pub(super) fn port_extract(families: usize, writers: usize, protected: bool) -> usize {
    NATIVE_EXTRACT_ENTRIES + families + usize::from(protected) * writers
}

/// Sizes of the immutable port input and its address-bound output. A zero write
/// still counts as a writer occurrence and a writing family/cycle group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RamPortCounts {
    pub occurrences: usize,
    pub writers: usize,
    pub cycles: usize,
    pub groups: usize,
    pub writer_groups: usize,
    pub families: usize,
    pub writer_families: usize,
    pub protected: bool,
}

impl RamPortCounts {
    // The verifier fixes the family slots and protection polynomial. Only
    // the physical event directory and its lane tables can shrink at binding.
    pub(super) fn covers(self, live: Self) -> bool {
        live.families == self.families
            && live.writer_families == self.writer_families
            && live.protected == self.protected
            && live.cycles <= self.cycles
            && live.groups <= self.groups
            && live.writer_groups <= self.writer_groups
            && live.occurrences <= self.occurrences
            && live.writers <= self.writers
    }

    pub(super) fn sort_entries(cycles: usize, reads: usize, writes: usize) -> Option<usize> {
        // The reference field is 31 bits. The stable radix prefix uses u32 totals.
        if reads > 1 << 31 || writes > 1 << 31 {
            return None;
        }
        cycles
            .checked_add(reads)?
            .checked_add(writes)
            .filter(|&count| u32::try_from(count).is_ok())
    }

    fn check(self, cycles: usize) -> Result<usize, CudaError> {
        let Self {
            occurrences,
            writers,
            cycles: occupied_cycles,
            groups,
            writer_groups,
            families,
            writer_families,
            protected,
        } = self;
        let entries = Self::sort_entries(cycles, occurrences, writers)
            .ok_or(RamRequestError::PortEncoding)?;
        if writers > occurrences
            || occupied_cycles > cycles.min(groups)
            || families > groups
            || groups > occurrences
            || writer_groups > groups.min(writers)
            || writer_families > families.min(writer_groups)
            || (occurrences != 0 && (occupied_cycles == 0 || groups == 0 || families == 0))
            || (writers != 0 && (writer_groups == 0 || writer_families == 0))
            || (protected && writers == 0)
        {
            return Err(RamRequestError::PortShape.into());
        }
        Ok(entries)
    }
}

/// Every RAM-owned allocation, excluding device source groups and Inc.
/// Each phase uses the same rank banks and checkpoint arena. The compact read
/// weights reuse the half-length selector bank before the cycle rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamAllocationPlan {
    cycles: usize,
    address_bits: usize,
    initial: usize,
    groups: usize,
    entries: usize,
    ports: RamPortCounts,
}
impl RamAllocationPlan {
    /// Sizes the occupied preparation and the overlap at the address-to-cycle transition.
    pub fn with_ports(
        cycles: usize,
        address_bits: usize,
        initial: usize,
        ports: RamPortCounts,
    ) -> Result<Self, CudaError> {
        if !(1..=ADDRESS_BITS).contains(&address_bits) {
            return Err(RamRequestError::AddressBits {
                bits: address_bits,
                supported: ADDRESS_BITS,
            }
            .into());
        }
        let words = 1_u64 << address_bits;
        if initial as u128 > u128::from(words) {
            return Err(RamRequestError::InitialCount {
                count: initial,
                words,
            }
            .into());
        }
        if cycles < 2 || !cycles.is_power_of_two() || cycles > u32::MAX as usize {
            return Err(GeometryError::Envelope { cycles }.into());
        }
        let entries = ports.check(cycles)?;
        let groups = 1_usize << address_bits.saturating_sub(PHASE_BITS);
        let plan = Self {
            cycles,
            address_bits,
            initial,
            groups,
            entries,
            ports,
        };
        let _ = plan.bytes()?;
        Ok(plan)
    }
    /// Reservation bytes including the largest checkpoint phase and the overlap
    /// of port input and output at the last address bind.
    pub fn bytes(&self) -> Result<u64, CudaError> {
        let n = self.cycles as u128;
        let blocks = self.blocks() as u128;
        // Addresses, two rank banks; three metadata words/block; group offsets;
        // Radix counts, sparse initial pairs, half/quarter cycle banks,
        // checkpoints, split equality and protection controls.
        let integers = 3 * self.entries as u128
            + 3 * blocks
            + (self.groups as u128 + 1)
            + 2 * (self.entries.div_ceil(BLOCK_ENTRIES) as u128 + 1)
            + 2 * self.initial.max(1) as u128;
        let fields = n
            + 2 * (n / 4).max(1)
            + self.checkpoint_entries() as u128
            + 2 * equality_entries(self.cycles) as u128
            + self.control_entries() as u128
            + 64
            + PARTIAL_ENTRIES as u128
            + self.mailbox_entries() as u128
            + self.cycles.div_ceil(BLOCK_ENTRIES) as u128;
        u64::try_from(8 * integers + 16 * fields + self.port_bytes()).map_err(|_| {
            GeometryError::Envelope {
                cycles: self.cycles,
            }
            .into()
        })
    }

    fn port_bytes(&self) -> u128 {
        let ports = self.ports;
        if ports.occurrences == 0 {
            return 0;
        }
        let cycles = ports.cycles as u128;
        let groups = ports.groups as u128;
        let families = ports.families as u128;
        24 * ports.occurrences as u128
            + 20 * ports.writers as u128
            + 16 * (cycles + 1)
            + 16 * (groups + 1)
            + 4 * groups
            + 8 * (families + 1)
            + 16 * self.address_bits as u128 * u128::from(ports.protected)
            + 32 * (cycles + groups)
            + 20 * ports.writer_groups as u128
    }
    pub fn cycles(&self) -> usize {
        self.cycles
    }
    pub fn address_bits(&self) -> usize {
        self.address_bits
    }
    pub(super) fn entries(&self) -> usize {
        self.entries
    }
    pub(super) fn entry_chunks(&self) -> usize {
        self.entries.div_ceil(BLOCK_ENTRIES)
    }
    pub(super) fn cycle_chunks(&self) -> usize {
        self.cycles.div_ceil(BLOCK_ENTRIES)
    }
    pub(super) fn mailbox_entries(&self) -> usize {
        let ports = self.ports;
        if ports.occurrences == 0 {
            return 8;
        }
        port_extract(ports.families, ports.writer_families, ports.protected).max(PORT_CYCLE_REPLY)
    }
    pub(crate) fn blocks(&self) -> usize {
        self.entry_chunks() + self.groups
    }
    pub(crate) fn groups(&self) -> usize {
        self.groups
    }
    pub(crate) fn checkpoint_entries(&self) -> usize {
        // Sort counts/bases are u32; wide group boundaries/offsets are u64.
        // Both reuse the F128 checkpoint arena before deltas overwrite it.
        (self.blocks() * PHASE_CELLS)
            .max((PHASE_CELLS * (self.entry_chunks() + 1)).div_ceil(4))
            .max(self.groups + 1)
            .max(10 * self.cycle_chunks())
    }
    pub(crate) fn address_eq_entries(&self) -> usize {
        2 << self.address_bits.div_ceil(2)
    }
    pub(super) fn control_entries(&self) -> usize {
        2 * self.address_eq_entries() + CHECKPOINT_BINDS + PROTECTION_FIELDS
    }
}

/// Least-significant-digit passes over the address bits above a scan phase.
/// Phases with no upper bits (`phase_end == address_bits`) take zero radix passes.
#[derive(Clone, Copy)]
pub(crate) struct RadixSort {
    shift: u32,
    bits: u32,
}
impl RadixSort {
    pub(crate) const fn new(address_bits: u32, phase_end: u32) -> Self {
        Self {
            shift: phase_end,
            bits: address_bits - phase_end,
        }
    }
    pub(crate) const fn passes(self) -> u32 {
        self.bits.div_ceil(PHASE_BITS as u32)
    }
    pub(crate) fn steps(self) -> impl ExactSizeIterator<Item = (u32, u32)> {
        (0..self.passes()).map(move |pass| (self.shift(pass), self.width(pass)))
    }
    pub(super) fn shift(self, pass: u32) -> u32 {
        let passes = self.passes();
        if passes == 0 {
            return self.shift;
        }
        let base = self.bits / passes;
        let rem = self.bits % passes;
        self.shift + pass * base + pass.min(rem)
    }
    pub(super) fn width(self, pass: u32) -> u32 {
        let passes = self.passes();
        if passes == 0 {
            return 0;
        }
        let base = self.bits / passes;
        let rem = self.bits % passes;
        base + u32::from(pass < rem)
    }
}

/// Fixed ABI shared with `cuda/ram/ram.cu`. Pointer slots are row records, rank banks,
/// the scan tickets and per-chunk row counts (the sort counts live in the
/// checkpoint arena), block triples, group boundaries, checkpoints, sparse initial pairs, Inc,
/// cycle/phase/global equality tables, checkpoint challenges, word weights, partials,
/// mailbox, current/next cycle banks, cycle totals, equality
/// halves, decoded RAM chunks and store flags. All point to live allocations.
/// The slot map is shared verbatim with the C ABI:
/// `p[0..=24]`: row_records, rank, next_rank, tickets_and_rows, block_triples, group_offsets,
/// checkpoints, initial_words, Inc, cycle_eq, phase_eq, checkpoint_challenges, address_eq,
/// word_eq, partials, mailbox, current_A, current_V, next_A, next_V,
/// reserved, cycle_totals, cycle_halves, decoded_RAM, decoded_store. Slot 17
/// stores the compact read weights before the cycle rounds.
/// `n[0..=12]`: cycles, chunks, block_capacity, group_capacity, initial_count,
/// checkpoint_entries, partial_entries, cycle_eq_entries, address_eq_entries,
/// RAM_bytes, store_bytes, challenge_low64, mailbox_entries.
/// `x[0..=15]`: phase_start, phase_width, bound_address_bits, packed,
/// sort_shift, cycle_eq_low_bits, phase_eq_low_bits, checkpoint_binds,
/// address_eq_low_bits, grid_blocks, cycle_binds, halves_low_bits,
/// halves_high_bits, halves_high_offset, RAM_stride, store_stride.
/// `x[16..19]` holds the RAM chunk shifts, one byte each;
/// `x[19]` is the protection controls' offset from `p[10]` in fields, `x[20]`
/// their bound count (zero for a relation with no protection).
/// Scheduled Read uses `x[21]` for the fault index and `x[22]` for port compaction.
/// `x[24]` is address_bits;
/// `x[25..27]` holds challenge_high64 as two limbs; `x[27]` selects the packed cycle
/// kernel (0: chunk moments, 1: prefix and first reply, 2: first bind and next reply).
/// The phase table, checkpoint challenges and address table (`p[10..=12]`) lie in one allocation.
/// `x[28..31]`: radix pass width, pass index, pass count.
/// `x[31]`: initial words are a contiguous prefix instead of sorted pairs.
/// The suffix mass weights omitted rows in entries and omitted pairs in cycle rounds.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct RamArgs {
    pub p: [u64; 25],
    pub n: [u64; 13],
    pub x: [u32; 32],
    pub suffix_mass: [u64; 2],
    pub ports: RamPortArgs,
    pub port_cycle: RamPortCycleArgs,
}

/// The sparse addresses and payloads are in chronological cycle order. Each
/// directory row holds [cycle, first read, first write, first family group].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct RamPortArgs {
    pub cycles: u64,
    pub occurrences: u64,
    pub reads: u64,
    pub writers: u64,
    pub deltas: u64,
    pub q: u64,
    pub entries: u64,
    pub occupied_cycles: u64,
    pub read_count: u64,
    pub writer_count: u64,
    pub q_prefix: [u64; 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct RamPortCycleArgs {
    pub groups: u64,
    pub family_offsets: u64,
    pub family_groups: u64,
    pub projected: u64,
    pub group_reads: u64,
    pub prefixes: u64,
    pub writer_cycles: u64,
    pub writer_weights: u64,
    pub group_count: u64,
    pub family_count: u64,
    pub writer_groups: u64,
    pub writer_families: u64,
    pub eq_prefix: [u64; 2],
    pub point: [u64; 2],
}

#[cfg(test)]
mod tests;
