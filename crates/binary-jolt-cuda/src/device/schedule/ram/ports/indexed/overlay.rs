//! Relative placements for Stage A. Offsets start at the corresponding active
//! row, or at the end of active storage for phase scratch. Each child gets
//! its own lease. Stage A must order every alias after its predecessor's last read.

use super::super::PROGRESS_WORDS;
use super::replay::{ReplayPlan, RECEIPT_WORDS};
use super::{aligned, invalid, Extents, ScheduleError, MAX_RULES, MIB, TILE};
pub use crate::device::schedule::ram::address::Work as AddressTable;
use crate::device::schedule::ram::address::{address_tables, MAX_RANGES};
use crate::device::schedule::ram::allocation::RamPortCounts;
use crate::device::schedule::ram::cycle::chunk_fields;
use crate::device::schedule::ram::value::suffix_fields;
use crate::device::schedule::ram::{
    bank_fields, point_fields, suffix_fields as read_suffix_fields, CHUNK, SCRATCH_FIELDS,
};
use crate::device::schedule::registers::{ReadSizes, ValueSizes, INC_MAP_FIELDS};
use binary_jolt_arith::Configuration;
use jolt_field::F128;
use std::mem::size_of;
use std::ops::Range;

/// Element counts for both the resident shape and the indexed overlay.
/// Only records use u64. The other tables store fields.
pub(crate) struct PortFields {
    pub(crate) occurrences: usize,
    pub(crate) writers: usize,
    pub(crate) reads: usize,
    pub(crate) deltas: usize,
    pub(crate) blocks: usize,
    pub(crate) q: usize,
    pub(crate) point: usize,
    pub(crate) target: usize,
    pub(crate) records: usize,
    pub(crate) prefix: usize,
    pub(crate) rule_table: usize,
    pub(crate) directory: usize,
    pub(crate) projected: usize,
    pub(crate) shares: usize,
}

impl PortFields {
    pub(crate) fn new(
        counts: RamPortCounts,
        bits: usize,
        rule_count: usize,
        prefix_capacity: usize,
    ) -> Self {
        Self {
            occurrences: counts.occurrences.div_ceil(2).max(1),
            writers: counts.writers.div_ceil(4).max(1),
            reads: counts.occurrences.max(1),
            deltas: counts.writers.max(1),
            blocks: counts.groups.div_ceil(TILE).max(1),
            q: bits,
            point: 34,
            target: 1,
            records: counts.groups,
            prefix: prefix_capacity.max(1),
            rule_table: 2 * rule_count,
            directory: counts.cycles + 1,
            projected: 5 * counts.groups + 1,
            shares: 2 * counts.families,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arena {
    Images,
    History,
    Control,
    Scratch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    Replay,
    Slots,
    Cycles,
    Pack,
    Address,
    Extraction,
    RamCycles,
    ReadTerminal,
    Value,
    Reduce,
    Drain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Member {
    Output,
    RamRead,
    RegisterRead,
    RamValue,
    RegisterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Buffer {
    InitialImage,
    FinalImage,
    Keys(usize),
    Payload(usize),
    Ordinals,
    Bases,
    Presence,
    Summaries,
    LoadMask,
    StoreMask,
    Recipes,
    Ledger,
    ReplayReceipt,
    Progress,
    RamDraws,
    BitDraws,
    Records,
    Prefix,
    Inc,
    IncMap,
    Operands,
    PackedAddresses,
    Directory,
    Projected,
    Shares,
    RuleTable,
    Occurrences,
    Writers,
    Reads,
    Deltas,
    Blocks,
    Protection,
    Point,
    Target,
    Address(AddressTable),
    Io,
    SparseInitial,
    Checkpoints,
    Ranges,
    Gamma,
    Lift,
    Chunks,
    Bank {
        member: Member,
        bank: usize,
        column: usize,
    },
    Constants(Member),
    Suffix(Member),
    Scratch(Member),
    Draws(Member),
    Weights(Member),
    ValueAddress,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Allocation {
    pub buffer: Buffer,
    pub arena: Arena,
    /// Half-open aligned byte range. Both lifetime endpoints are inclusive.
    pub bytes: Range<usize>,
    pub first: Phase,
    pub last: Phase,
}

impl Allocation {
    fn overlaps(&self, other: &Self) -> bool {
        self.arena == other.arena
            && self.bytes.start < other.bytes.end
            && other.bytes.start < self.bytes.end
    }
}

#[derive(Debug)]
pub struct Overlay {
    allocations: Vec<Allocation>,
}

impl Overlay {
    pub fn allocations(&self) -> &[Allocation] {
        &self.allocations
    }

    pub fn get(&self, buffer: Buffer) -> Option<&Allocation> {
        self.allocations.iter().find(|a| a.buffer == buffer)
    }

    pub fn predecessors<'a>(
        &'a self,
        child: &'a Allocation,
    ) -> impl Iterator<Item = &'a Allocation> {
        self.allocations
            .iter()
            .filter(move |a| a.last < child.first && a.overlaps(child))
    }

    fn insert(&mut self, child: Allocation) -> Result<(), ScheduleError> {
        if child.first > child.last
            || self.allocations.iter().any(|a| {
                a.buffer == child.buffer
                    || (a.first <= child.last && child.first <= a.last && a.overlaps(&child))
            })
        {
            return Err(invalid());
        }
        self.allocations.push(child);
        Ok(())
    }

    /// Compact native controls have no ports, Z history or extended rank range.
    pub fn native(log_t: u32, address_bits: usize) -> Result<Self, ScheduleError> {
        let mut plan = Self {
            allocations: Vec::new(),
        };
        plan.memory(log_t, address_bits, RamPortCounts::default())?;
        Ok(plan)
    }
}

struct Window {
    arena: Arena,
    bytes: Range<usize>,
}

impl Window {
    fn new(arena: Arena, mib: Range<usize>) -> Self {
        Self {
            arena,
            bytes: mib.start * MIB..mib.end * MIB,
        }
    }

    fn scratch(mib: Range<usize>) -> Self {
        Self::new(Arena::Scratch, mib)
    }

    fn place<T>(
        &mut self,
        plan: &mut Overlay,
        (first, last): (Phase, Phase),
        tables: impl IntoIterator<Item = (Buffer, usize)>,
    ) -> Result<(), ScheduleError> {
        for (buffer, count) in tables {
            let len = aligned(count, size_of::<T>())?;
            let start = self.bytes.start;
            let end = start
                .checked_add(len)
                .filter(|&n| n > start && n <= self.bytes.end)
                .ok_or_else(invalid)?;
            plan.insert(Allocation {
                buffer,
                arena: self.arena,
                bytes: start..end,
                first,
                last,
            })?;
            self.bytes.start = end;
        }
        Ok(())
    }
}

fn banks(
    member: Member,
    sizes: [usize; 2],
    columns: usize,
) -> impl Iterator<Item = (Buffer, usize)> {
    sizes.into_iter().enumerate().flat_map(move |(bank, n)| {
        (0..columns).map(move |column| {
            (
                Buffer::Bank {
                    member,
                    bank,
                    column,
                },
                n.max(1),
            )
        })
    })
}

impl ReplayPlan {
    pub fn overlay(&self, prefix_capacity: usize) -> Result<Overlay, ScheduleError> {
        let (log_t, bits) = self.dimensions();
        let mut plan = Overlay {
            allocations: Vec::new(),
        };
        plan.history(self)?;
        plan.endpoints()?;
        plan.memory(log_t, bits, self.counts())?;
        plan.ports(self.counts(), bits, self.recipes().len(), prefix_capacity)?;
        Ok(plan)
    }
}

impl Overlay {
    fn history(&mut self, replay: &ReplayPlan) -> Result<(), ScheduleError> {
        let (log_t, _) = replay.dimensions();
        let e = Extents::new(log_t, replay.counts().groups)?;
        let retained = (Phase::Replay, Phase::Reduce);
        let directory = (Phase::Replay, Phase::Pack);
        Window::new(Arena::History, 0..162).place::<u64>(self, retained, replay.payloads())?;
        let history = |range| Window::new(Arena::History, range);
        if e.groups != 0 {
            history(162..166).place::<u8>(self, directory, [(Buffer::Ordinals, e.groups)])?;
        }
        history(166..168).place::<u32>(self, directory, [(Buffer::Bases, e.tiles + 1)])?;
        // Tape, fragments, checkpoint updates, raw M, then the original sheet.
        const TILE_START: usize = 528 + 224 + 17 + 216 + 2048;
        let mut tiles = Window::scratch(TILE_START..TILE_START + 16);
        let replay_only = (Phase::Replay, Phase::Replay);
        tiles.place::<u64>(self, replay_only, [(Buffer::Presence, e.maps)])?;
        tiles.place::<u32>(self, replay_only, [(Buffer::Summaries, e.summaries)])?;
        let control = |range| Window::new(Arena::Control, range);
        let masks = replay
            .cycle_maps()
            .into_iter()
            .zip([Buffer::LoadMask, Buffer::StoreMask])
            .filter_map(|(present, mask)| present.then_some((mask, e.maps)));
        control(0..16).place::<u64>(self, retained, masks)?;
        control(16..24).place::<F128>(self, retained, [(Buffer::Recipes, 2 * MAX_RULES)])?;
        let mut ledger = control(32..40);
        let drain = (Phase::Replay, Phase::Drain);
        ledger.place::<u64>(self, drain, [(Buffer::ReplayReceipt, RECEIPT_WORDS)])?;
        ledger.place::<u32>(self, drain, [(Buffer::Ledger, 1 + MAX_RULES)])?;
        ledger.place::<u64>(
            self,
            (Phase::Pack, Phase::Drain),
            [(Buffer::Progress, PROGRESS_WORDS)],
        )
    }

    fn endpoints(&mut self) -> Result<(), ScheduleError> {
        let mut endpoints = Window::new(Arena::Control, 40..56);
        endpoints.place::<F128>(
            self,
            (Phase::Address, Phase::Reduce),
            [(Buffer::RamDraws, 32)],
        )?;
        endpoints.place::<F128>(self, (Phase::Slots, Phase::Reduce), [(Buffer::BitDraws, 6)])
    }

    fn ports(
        &mut self,
        counts: RamPortCounts,
        bits: usize,
        rules: usize,
        prefix: usize,
    ) -> Result<(), ScheduleError> {
        let RamPortCounts {
            occurrences: o,
            writers: w,
            groups: g,
            writer_groups: u,
            ..
        } = counts;
        // Independent admission bounds. Projected writer data already belongs
        // to the shared tables and incurs no second allocation.
        if counts.cycles != g
            || counts.protected != (counts.writer_families != 0)
            || !(1..=MAX_RULES).contains(&rules)
            || 24 * o + 20 * w + 100 * g + 20 * u + 32 + 8 * (MAX_RULES + 1) + 400 > 768 * MIB
            || 24 * (o + w) + 16384 * (o + w).div_ceil(CHUNK) > 480 * MIB
            || 20 * w + 32 * u + 80 * u + 8 * (u + 1) > 512 * MIB
        {
            return Err(invalid());
        }
        let f = PortFields::new(counts, bits, rules, prefix);
        if f.records != 0 {
            Window::scratch(1024..1056).place::<u64>(
                self,
                (Phase::Pack, Phase::Reduce),
                [(Buffer::Records, f.records)],
            )?;
        }
        if prefix != 0 {
            Window::scratch(1056..1088).place::<F128>(
                self,
                (Phase::Slots, Phase::Reduce),
                [(Buffer::Prefix, f.prefix)],
            )?;
        }
        Window::scratch(2752..3136).place::<F128>(
            self,
            (Phase::Pack, Phase::Value),
            [
                (Buffer::Directory, f.directory),
                (Buffer::Projected, f.projected),
                (Buffer::Shares, f.shares),
                (Buffer::RuleTable, f.rule_table),
            ],
        )?;
        Window::scratch(3648..4416).place::<F128>(
            self,
            (Phase::Pack, Phase::ReadTerminal),
            [
                (Buffer::Occurrences, f.occurrences),
                (Buffer::Writers, f.writers),
                (Buffer::Reads, f.reads),
                (Buffer::Deltas, f.deltas),
                (Buffer::Blocks, f.blocks),
                (Buffer::Protection, f.q),
                (Buffer::Point, f.point),
                (Buffer::Target, f.target),
            ],
        )
    }
}

impl Overlay {
    fn memory(
        &mut self,
        log_t: u32,
        bits: usize,
        counts: RamPortCounts,
    ) -> Result<(), ScheduleError> {
        if !(1..=26).contains(&log_t) || !(1..=25).contains(&bits) {
            return Err(invalid());
        }
        let log_t = log_t as usize;
        let (plan, tables) = address_tables(log_t, bits, counts)?;
        let occupied = counts.families != 0;
        let p = if occupied { 1088 } else { 256 };
        let rank_base = if occupied { 4704 } else { p + 2048 };
        let peers = if occupied { 8000 } else { p + 4864 };
        let mut ranks = Window::scratch(rank_base..peers);
        let mut tiles = Window::scratch(4416..4704);
        let mut compact = Window::scratch(p + 1664..p + 2048);
        let mut small = Window::scratch(peers + 1536..peers + 1600);
        let read_phase = (Phase::Address, Phase::ReadTerminal);
        let shared = (Phase::Pack, Phase::Value);
        let value_phase = (Phase::Value, Phase::Value);
        for (table, n) in tables {
            let region = match table {
                AddressTable::Records
                | AddressTable::RankA
                | AddressTable::RankB
                | AddressTable::Checkpoints
                | AddressTable::Weights => &mut ranks,
                AddressTable::Representatives if !occupied => &mut compact,
                _ if occupied => &mut tiles,
                _ => &mut small,
            };
            let first = if table == AddressTable::Records {
                Phase::Pack
            } else {
                Phase::Address
            };
            region.place::<F128>(
                self,
                (first, Phase::Extraction),
                [(Buffer::Address(table), n)],
            )?;
        }
        let words = 1 << bits;
        Window::new(Arena::Images, 0..512).place::<F128>(
            self,
            (Phase::Replay, Phase::Reduce),
            [
                (Buffer::InitialImage, words / 2),
                (Buffer::FinalImage, words / 2),
            ],
        )?;
        Window::scratch(p..p + 1024).place::<F128>(
            self,
            (Phase::Cycles, Phase::Value),
            [(Buffer::Inc, plan.cycles())],
        )?;
        let packed = ((bits.div_ceil(8) + 1) * plan.cycles()).div_ceil(size_of::<F128>());
        Window::scratch(p + 1344..p + 1664).place::<F128>(
            self,
            shared,
            [(Buffer::PackedAddresses, packed)],
        )?;
        let register_bits = Configuration::RV64I.log_register_count();
        let read = ReadSizes::new(log_t, register_bits);
        let value = ValueSizes::new(log_t, register_bits);
        let mut sources = Window::scratch(p + 1024..p + 1344);
        sources.place::<F128>(
            self,
            shared,
            [
                (Buffer::Operands, read.operands),
                (Buffer::IncMap, INC_MAP_FIELDS),
            ],
        )?;
        sources.place::<F128>(
            self,
            read_phase,
            [
                (Buffer::Constants(Member::RegisterRead), read.constants),
                (Buffer::Suffix(Member::RegisterRead), read.eq),
                (Buffer::Scratch(Member::RegisterRead), read.scratch),
            ],
        )?;
        for (member, rounds) in [(Member::Output, bits), (Member::RamRead, log_t)] {
            let eq = read_suffix_fields(rounds)?;
            sources.place::<F128>(
                self,
                read_phase,
                [
                    (Buffer::Draws(member), rounds),
                    (Buffer::Suffix(member), eq),
                    (Buffer::Weights(member), point_fields(bits)),
                ],
            )?;
            // `explicit.cuh` reads `ram.cycle.scratch + kState + kPw` at Value entry,
            // so RamRead scratch remains live through Phase::Value.
            let scratch_phase = if member == Member::RamRead {
                (Phase::Address, Phase::Value)
            } else {
                read_phase
            };
            sources.place::<F128>(
                self,
                scratch_phase,
                [(Buffer::Scratch(member), SCRATCH_FIELDS)],
            )?;
        }
        small.place::<F128>(
            self,
            read_phase,
            [
                (Buffer::Checkpoints, read.checkpoints),
                (Buffer::Ranges, MAX_RANGES),
            ],
        )?;
        // `explicit.cuh` writes Gamma during comparison completion at Phase::Pack.
        small.place::<F128>(
            self,
            (Phase::Pack, Phase::ReadTerminal),
            [(Buffer::Gamma, 1), (Buffer::Lift, 64)],
        )?;
        small.place::<F128>(
            self,
            read_phase,
            [(Buffer::Chunks, chunk_fields(log_t).ok_or_else(invalid)?)],
        )?;
        Window::scratch(peers..peers + 768).place::<F128>(
            self,
            read_phase,
            banks(Member::Output, bank_fields(bits).ok_or_else(invalid)?, 2),
        )?;
        Window::scratch(peers + 768..peers + 1024).place::<F128>(
            self,
            read_phase,
            [(Buffer::Io, words / 2)],
        )?;
        if !occupied {
            Window::scratch(peers + 1024..peers + 1536).place::<F128>(
                self,
                read_phase,
                [(Buffer::SparseInitial, words)],
            )?;
        }
        Window::scratch(peers + 1600..peers + 3136).place::<F128>(
            self,
            read_phase,
            banks(Member::RegisterRead, [read.a, read.b], 2),
        )?;
        let ram_banks = bank_fields(log_t).ok_or_else(invalid)?;
        Window::scratch(rank_base..peers).place::<F128>(
            self,
            (Phase::RamCycles, Phase::ReadTerminal),
            banks(Member::RamRead, ram_banks, 2),
        )?;
        let value_base = if occupied { 3648 } else { rank_base };
        Window::scratch(value_base..value_base + 3456).place::<F128>(
            self,
            value_phase,
            banks(Member::RegisterValue, [value.a, value.b], 3).chain(banks(
                Member::RamValue,
                ram_banks,
                3,
            )),
        )?;
        sources.place::<F128>(
            self,
            value_phase,
            [
                (Buffer::Constants(Member::RegisterValue), value.constants),
                (Buffer::Suffix(Member::RegisterValue), value.lt),
                (Buffer::Scratch(Member::RegisterValue), value.scratch),
                (Buffer::Draws(Member::RamValue), log_t),
                (Buffer::Suffix(Member::RamValue), suffix_fields(log_t)?),
                (Buffer::Constants(Member::RamValue), 3),
                (Buffer::ValueAddress, bits),
                (Buffer::Weights(Member::RamValue), point_fields(bits)),
                (Buffer::Scratch(Member::RamValue), SCRATCH_FIELDS),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (c) The peak rank count needs aligned children and an extraction fence before reuse.
    #[test]
    fn peak_read_children_and_alias_predecessors() -> Result<(), ScheduleError> {
        let counts = RamPortCounts {
            occurrences: 11_025_338,
            writers: 6_000_000,
            cycles: 3_568_128,
            groups: 3_568_128,
            writer_groups: 2_000_000,
            families: 8,
            writer_families: 6,
            protected: true,
        };
        let mut plan = Overlay {
            allocations: Vec::new(),
        };
        plan.endpoints()?;
        plan.memory(26, 25, counts)?;
        plan.ports(counts, 25, MAX_RULES, 1 << 21)?;
        let records = Buffer::Address(AddressTable::Records);
        let bank = Buffer::Bank {
            member: Member::RamRead,
            bank: 0,
            column: 0,
        };
        for (buffer, phase) in [
            (Buffer::RamDraws, Phase::Address),
            (records, Phase::Pack),
            (Buffer::Lift, Phase::Pack),
            (records, Phase::Extraction),
            (bank, Phase::RamCycles),
            (Buffer::Directory, Phase::Value),
            (Buffer::Projected, Phase::Value),
            (Buffer::Shares, Phase::Value),
            (Buffer::RuleTable, Phase::Value),
            (Buffer::Records, Phase::Reduce),
            (Buffer::Prefix, Phase::Reduce),
        ] {
            let a = plan.get(buffer).ok_or_else(invalid)?;
            assert!((a.first..=a.last).contains(&phase));
        }
        for child in plan.allocations() {
            assert!(child.bytes.start.is_multiple_of(256) && child.bytes.end.is_multiple_of(256));
            for prior in plan.allocations() {
                if prior.buffer != child.buffer
                    && prior.first <= child.first
                    && prior.overlaps(child)
                {
                    assert!(
                        prior.last < child.first && plan.predecessors(child).any(|p| p == prior)
                    );
                }
            }
        }
        let mut early = plan.get(records).ok_or_else(invalid)?.clone();
        early.buffer = Buffer::SparseInitial;
        early.first = Phase::Extraction;
        early.last = Phase::Extraction;
        assert!(plan.insert(early).is_err());
        for capacity in [(1 << 21) + 1, usize::MAX] {
            let mut fresh = Overlay {
                allocations: Vec::new(),
            };
            assert!(fresh.ports(counts, 25, MAX_RULES, capacity).is_err());
        }
        Ok(())
    }

    // keep: (c) Native address weights fit without reserving the port extension.
    #[test]
    fn compact_controls_use_no_port_extension() -> Result<(), ScheduleError> {
        let plan = Overlay::native(26, 25)?;
        assert!(plan.get(Buffer::Address(AddressTable::Weights)).is_some());
        assert!(plan.get(Buffer::Records).is_none());
        assert!(Overlay::native(27, 25).is_err());
        assert!(Overlay::native(26, 26).is_err());
        Ok(())
    }
}
