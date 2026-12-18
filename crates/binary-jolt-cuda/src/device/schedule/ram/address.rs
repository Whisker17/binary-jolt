use std::ffi::c_void;
use std::ops::RangeInclusive;
use std::ptr;

use binary_jolt_kernels::ram::RamRound;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_transcript::schedule::Failure;
use jolt_field::F128;

pub(crate) use super::allocation::PROTECTED_RANGES as MAX_RANGES;
use super::allocation::{
    equality_entries, RadixSort, RamAllocationPlan, RamArgs, RamPortArgs, RamPortCounts,
    CHECKPOINT_BINDS,
};
use super::batch::Projection;
use super::ports::{AddressPorts, RawHistory};
use super::{disjoint, RamInitial, RamRanges, RamTrace, MAX_BLOCKS, MAX_POINT_BITS};
use crate::device::ffi::{Handle, Status, SUCCESS};
use crate::device::schedule::outer::{equality, Slots, Table};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ExpandedTrace, ProofContext, Shape, TableId};
#[cfg(test)]
use crate::CudaError;

pub(super) const PARTIAL_STRIDE: usize = 32;
const MESSAGE_FIELDS: usize = 1 + 27;
const TABLES: usize = 13;

enum DeviceRound {
    Scan {
        phase_start: usize,
        phase_width: usize,
        bit: usize,
        pack_bits: usize,
        recent: usize,
    },
    Cached {
        mode: u32,
    },
}

/// Number of address bits packed into one occupied scan when `rem` bits remain in the phase.
fn occupied_step_width(rem: usize) -> usize {
    match rem {
        3 | 5 | 6 => 3,
        2 | 4 | 7.. => 2,
        _ => 1,
    }
}

fn device_round(
    round: usize,
    address_bits: usize,
    log_t: usize,
    occupied: bool,
) -> Option<DeviceRound> {
    if !occupied {
        return match RamRound::of(round, address_bits, log_t)? {
            RamRound::Address {
                phase_start,
                phase_width,
                bit,
                packed,
            } => {
                let recent = if matches!(
                    RamRound::of(round.wrapping_sub(1), address_bits, log_t),
                    Some(RamRound::CachedAddress)
                ) {
                    2
                } else {
                    usize::from(bit != 0)
                };
                Some(DeviceRound::Scan {
                    phase_start,
                    phase_width,
                    bit,
                    pack_bits: 1 + usize::from(packed),
                    recent,
                })
            }
            RamRound::CachedAddress => Some(DeviceRound::Cached { mode: 2 }),
            RamRound::Materialise | RamRound::Cycle => None,
        };
    }
    let RamRound::Address {
        phase_start,
        phase_width,
        bit,
        ..
    } = RamRound::with_ports(round, address_bits, log_t)?
    else {
        return None;
    };
    let (mut cursor, mut prev_width) = (0, 0);
    while cursor < phase_width {
        let width = occupied_step_width(phase_width - cursor);
        if bit < cursor + width {
            return Some(if bit == cursor {
                DeviceRound::Scan {
                    phase_start,
                    phase_width,
                    bit,
                    pack_bits: width,
                    recent: prev_width,
                }
            } else {
                let offset = bit - cursor;
                let mode = if width == 3 && offset == 1 { 7 } else { 5 };
                DeviceRound::Cached { mode }
            });
        }
        prev_width = width;
        cursor += width;
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    Records,
    RankA,
    RankB,
    Tickets,
    Blocks,
    Groups,
    Checkpoints,
    Representatives,
    Weights,
    Controls,
    Partials,
    Message,
    CycleEq,
}

fn table_shape() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

/// The radix plan sizes physical entries. Family claims and protection slots
/// are sized separately from the verifier plan, including empty partitions.
pub(super) fn address_plan(
    cycles: usize,
    bits: usize,
    counts: RamPortCounts,
) -> Result<RamAllocationPlan, ScheduleError> {
    if counts.writer_families > counts.families
        || counts.protected && counts.writer_families == 0
        || counts.families == 0 && counts != RamPortCounts::default()
    {
        return Err(table_shape());
    }
    let physical = RamPortCounts {
        families: counts.families.min(counts.groups),
        writer_families: counts.writer_families.min(counts.writer_groups),
        protected: counts.protected && counts.writers != 0,
        ..counts
    };
    RamAllocationPlan::with_ports(cycles, bits, 0, physical).map_err(|_| table_shape())
}

pub(crate) fn address_tables(
    log_t: usize,
    address_bits: usize,
    counts: RamPortCounts,
) -> Result<(RamAllocationPlan, [(Work, usize); TABLES]), ScheduleError> {
    let cycles = u32::try_from(log_t)
        .ok()
        .and_then(|bits| 1usize.checked_shl(bits))
        .ok_or_else(table_shape)?;
    let plan = address_plan(cycles, address_bits, counts)?;
    let rank_fields = plan.entries().div_ceil(2);

    let compact = counts.families == 0;
    let tables = [
        (Work::Records, rank_fields),
        (Work::RankA, rank_fields),
        (Work::RankB, rank_fields),
        (Work::Tickets, (plan.entry_chunks() + 1).div_ceil(2)),
        (Work::Blocks, (3 * plan.blocks()).div_ceil(2)),
        (Work::Groups, (plan.groups() + 1).div_ceil(2)),
        (Work::Checkpoints, plan.checkpoint_entries()),
        // Each compact read keeps its offset within a chunk of 4096 cycles.
        (
            Work::Representatives,
            if compact { cycles.div_ceil(16) } else { 1 },
        ),
        (Work::Weights, if compact { cycles / 2 } else { 1 }),
        (Work::Controls, plan.control_entries()),
        (
            Work::Partials,
            PARTIAL_STRIDE * plan.blocks().min(MAX_BLOCKS),
        ),
        (Work::Message, MESSAGE_FIELDS),
        (Work::CycleEq, equality_entries(cycles)),
    ];
    Ok((plan, tables))
}

/// Workspace for the chronological scan shared by all address rounds.
#[derive(Debug)]
pub(crate) struct AddressLayout {
    plan: RamAllocationPlan,
    counts: RamPortCounts,
    sizes: [usize; TABLES],
    ids: [TableId<F128>; TABLES],
}

impl AddressLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        log_t: usize,
        address_bits: usize,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        Self::declare_with_ports(shape, log_t, address_bits, live, RamPortCounts::default())
    }

    pub(crate) fn declare_with_ports(
        shape: &mut Shape,
        log_t: usize,
        address_bits: usize,
        live: RangeInclusive<u32>,
        counts: RamPortCounts,
    ) -> Result<Self, ScheduleError> {
        let (plan, tables) = address_tables(log_t, address_bits, counts)?;
        let sizes = tables.map(|(_, size)| size);
        let [a, b, c, d, e, f, g, h, i, j, k, l, m] =
            sizes.map(|size| shape.table(size, live.clone()));
        let ids = [a?, b?, c?, d?, e?, f?, g?, h?, i?, j?, k?, l?, m?];
        Ok(Self {
            plan,
            counts,
            sizes,
            ids,
        })
    }

    fn active(
        &self,
        counts: RamPortCounts,
    ) -> Result<(RamAllocationPlan, [usize; TABLES]), ScheduleError> {
        if counts == self.counts {
            return Ok((self.plan, self.sizes));
        }
        if !self.counts.covers(counts) {
            return Err(table_shape());
        }
        // A shorter directory can remove whole radix chunks. Launch scans
        // and reduce partials for the live entries only.
        let (plan, tables) = address_tables(
            self.plan.cycles().ilog2() as usize,
            self.plan.address_bits(),
            counts,
        )?;
        Ok((plan, tables.map(|(_, size)| size)))
    }

    pub(crate) fn prepare<'a>(
        &self,
        ctx: &ProofContext,
        r_cycle: &[F128],
        tables: AddressTables<'a>,
    ) -> Result<FoldedAddress<'a>, ScheduleError> {
        let bits = self.plan.address_bits();
        let cycles = self.plan.cycles();
        if tables.trace.address_bits() != bits
            || tables.initial.address_bits() != bits
            || tables.ranges.address_bits() != bits
            || tables.trace.log_t() != cycles.ilog2() as usize
            || r_cycle.len() != tables.trace.log_t()
            || tables.ranges.table().len() > MAX_RANGES
            || tables.inc.len() < cycles
            || tables.gamma.len() != 1
            || tables.lift.len() != 64
            || tables.compact_weights.is_some_and(|w| w.len() < cycles / 2)
            || tables
                .ports
                .as_ref()
                .is_some_and(|ports| !ports.fits_address(bits, !tables.ranges.table().is_empty()))
        {
            return Err(table_shape());
        }
        let counts = tables.ports.map(|ports| ports.counts).unwrap_or_default();
        let (plan, sizes) = self.active(counts)?;
        let (lo, hi) = r_cycle.split_at(r_cycle.len() / 2);
        let split: Vec<_> = equality(lo).into_iter().chain(equality(hi)).collect();
        let [a, b, c, d, e, f, g, h, i, j, k, l, m] = std::array::from_fn(|slot| {
            if slot == Work::CycleEq as usize {
                DeviceTable::from_host(ctx, self.ids[slot], &split).map(DeviceTable::into_read_only)
            } else {
                ctx.reserve(self.ids[slot], sizes[slot])
            }
        });
        let native = if tables.ports.is_none() {
            tables
                .expanded
                .map(|expanded| {
                    if !expanded
                        .ram_trace()
                        .is_some_and(|t| t.table().lease.same_claim(&tables.trace.table().lease))
                    {
                        return Err(table_shape());
                    }
                    let lease = |index: usize| {
                        expanded
                            .words()
                            .get(index)
                            .filter(|t| t.len() == cycles)
                            .map(DeviceTable::ordered_fields)
                            .ok_or_else(table_shape)
                    };
                    Ok::<_, ScheduleError>([
                        lease(TraceLayout::ram_read_value())?,
                        lease(TraceLayout::inc_word())?,
                    ])
                })
                .transpose()?
        } else {
            None
        };
        let folded = FoldedAddress {
            native,
            plan,
            tables,
            work: [a?, b?, c?, d?, e?, f?, g?, h?, i?, j?, k?, l?, m?],
        };
        if !disjoint(
            folded
                .inputs()
                .filter(|table| !table.is_empty())
                .map(Table::region),
        ) {
            return Err(table_shape());
        }
        Ok(folded)
    }
}

impl<'a> AddressPorts<'a> {
    fn fits_address(&self, bits: usize, masked: bool) -> bool {
        let counts = self.counts;
        counts.occurrences != 0
            && self.cycles.len() > counts.cycles
            && self.occurrences.len() >= counts.occurrences.div_ceil(2)
            && self.reads.len() >= counts.occurrences
            && self.writers.len() >= counts.writers.div_ceil(4)
            && self.deltas.len() >= counts.writers
            && self.q.map(DeviceTable::len) == counts.protected.then_some(bits)
            && (!masked || counts.writers == 0 || counts.protected)
    }

    fn address_inputs(&self) -> impl Iterator<Item = &'a DeviceTable<F128>> {
        let include_writers = self.counts.writers != 0;
        [self.cycles, self.occurrences, self.reads]
            .into_iter()
            .chain(
                [self.writers, self.deltas]
                    .into_iter()
                    .chain(self.q)
                    .filter(move |_| include_writers),
            )
    }

    fn address_args<'s>(
        &'s self,
        step: &impl Slots<&'s DeviceTable<F128>>,
        cycles: usize,
    ) -> Result<RamPortArgs, Failure> {
        let counts = self.counts;
        let address = |table| step.input(table).map(|p| p.addr() as u64);
        let mut args = RamPortArgs {
            cycles: address(self.cycles)?,
            occurrences: address(self.occurrences)?,
            reads: address(self.reads)?,
            entries: (cycles + counts.occurrences + counts.writers) as u64,
            occupied_cycles: counts.cycles as u64,
            read_count: counts.occurrences as u64,
            writer_count: counts.writers as u64,
            q_prefix: [1, 0],
            ..RamPortArgs::default()
        };
        if counts.writers != 0 {
            args.writers = address(self.writers)?;
            args.deltas = address(self.deltas)?;
            args.q = self.q.map(address).transpose()?.unwrap_or_default();
        }
        Ok(args)
    }

    fn cached_writes(
        &self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        masked: bool,
        blocks: usize,
    ) -> Result<(*const c_void, u32), Failure> {
        // A declared writer family can have a point but no writer leases.
        if self.counts.writers == 0 {
            return Ok((ptr::null(), 0));
        }
        let Some(q) = self.q else {
            return Ok((ptr::null(), 0));
        };
        let grid = if masked {
            self.counts
                .writers
                .div_ceil(256)
                .min(blocks.min(MAX_BLOCKS))
        } else {
            0
        };
        Ok((step.input(q)?, grid as u32))
    }
}

/// Read inputs shared with the RAM cycle rounds.
pub(crate) struct AddressTables<'a> {
    pub(crate) expanded: Option<&'a ExpandedTrace>,
    pub(crate) trace: &'a RamTrace,
    pub(crate) initial: &'a RamInitial,
    pub(crate) ranges: &'a RamRanges,
    pub(crate) gamma: &'a DeviceTable<F128>,
    pub(crate) lift: &'a DeviceTable<F128>,
    pub(crate) inc: &'a DeviceTable<F128>,
    pub(crate) ports: Option<AddressPorts<'a>>,
    /// Optional `cycles / 2`-field scratch bank (e.g. `cycle.a[0]`, unused until
    /// cycle round 1) enabling idle/repeated-read compaction in `Ports` mode
    /// with zero extra VRAM.
    pub(crate) compact_weights: Option<&'a DeviceTable<F128>>,
}

/// Native and port scans pack adjacent bits within a phase. Cached rounds
/// only rescan protected port writes.
pub(crate) struct FoldedAddress<'a> {
    plan: RamAllocationPlan,
    tables: AddressTables<'a>,
    native: Option<[DeviceTable<F128>; 2]>,
    work: [DeviceTable<F128>; TABLES],
}

impl FoldedAddress<'_> {
    pub(crate) fn inputs(&self) -> impl Iterator<Item = &DeviceTable<F128>> {
        self.work
            .iter()
            .chain(self.native.iter().flatten())
            .chain([
                self.tables.trace.table(),
                self.tables.initial.table(),
                self.tables.ranges.table(),
                self.tables.gamma,
                self.tables.lift,
                self.tables.inc,
            ])
            .chain(
                self.tables
                    .ports
                    .iter()
                    .flat_map(AddressPorts::address_inputs),
            )
            .chain(self.tables.compact_weights)
    }

    pub(crate) fn enqueue(
        &self,
        step: &Projection<'_, '_>,
        round: usize,
        address_draws: &[usize],
        input_claim: F128,
    ) -> Result<(Status, u8), Failure> {
        let address_bits = self.plan.address_bits();
        let log_t = self.tables.trace.log_t();
        let occupied = self.tables.ports.is_some();
        let degree = if occupied { 3 } else { 2 };
        let kind = device_round(round, address_bits, log_t, occupied).ok_or(Failure::TableShape)?;
        if address_draws.len() != address_bits
            || address_draws.first().copied() != Some(1)
            || address_draws
                .windows(2)
                .any(|pair| pair[0].checked_add(1) != Some(pair[1]))
        {
            return Err(Failure::TableShape);
        }
        let bound = address_draws.get(..round).ok_or(Failure::TableShape)?;
        let mut draws = [ptr::null(); MAX_POINT_BITS];
        for (pointer, &draw) in draws.iter_mut().zip(bound) {
            *pointer = step.draw(draw)?;
        }
        let previous = bound
            .last()
            .map_or(Ok(ptr::null()), |draw| step.draw(*draw))?;
        let (out, stream) = step.destination();
        let work = |i: Work| step.input(&self.work[i as usize]);
        let coefficient = step.draw(0)?;
        let status = step.status();
        let mut message = MessageArgs {
            partials: work(Work::Partials)?,
            state: work(Work::Message)?.cast_mut(),
            previous,
            coefficient,
            out,
            initial_claim: [
                input_claim.to_raw() as u64,
                (input_claim.to_raw() >> 64) as u64,
            ],
            status,
            grid: self.plan.blocks().min(MAX_BLOCKS) as u32,
            mode: 2,
            q: ptr::null(),
            round: round as u32,
            pad: 0,
        };
        let result = match kind {
            DeviceRound::Scan {
                phase_start,
                phase_width,
                bit,
                pack_bits,
                recent,
            } => {
                message.mode = match (occupied, pack_bits) {
                    (false, 1) => 0,
                    (false, 2) => 1,
                    (true, 1) => 3,
                    (true, 2) => 4,
                    (true, 3) => 6,
                    _ => return Err(Failure::TableShape),
                };
                let scan = self.scan_step(
                    step,
                    draws,
                    phase_start,
                    phase_width,
                    bit,
                    (pack_bits - 1) as u32,
                    recent,
                    status,
                )?;
                message.q = ptr::without_provenance(scan.args.ports.q as usize);
                // SAFETY: the layout bounds these work tables and the batch lends the
                // leased source tables and bound draws for this graph step.
                let status = unsafe { scan.enqueue(stream) };
                if status != SUCCESS {
                    return Ok((status, degree));
                }
                // SAFETY: same leases as the scan, with the batch's degree + 1 fields.
                unsafe { emit(&message, stream) }
            }
            DeviceRound::Cached { mode } if !previous.is_null() => {
                message.mode = mode;
                if let Some(ports) = &self.tables.ports {
                    (message.q, message.grid) = ports.cached_writes(
                        step,
                        !self.tables.ranges.table().is_empty(),
                        self.plan.blocks(),
                    )?;
                    if message.grid != 0 {
                        let direct = RamRound::with_ports(round, address_bits, log_t)
                            .ok_or(Failure::TableShape)?;
                        let mut scan = self.scan(step, draws, direct, status)?;
                        scan.args.x[7] = 0;
                        scan.args.x[9] = message.grid;
                        scan.controls.recent = 0;
                        // SAFETY: controls and port writers borrow the same stream-ordered leases.
                        let status = unsafe { build_controls(&scan.controls, stream) };
                        if status != SUCCESS {
                            return Ok((status, degree));
                        }
                        // SAFETY: cached_writes bounds the grid by the leased partials.
                        let status = unsafe { scan_launch(&scan, ScanKernel::PortWrites, stream) };
                        if status != SUCCESS {
                            return Ok((status, degree));
                        }
                    }
                }
                // SAFETY: the preceding packed scan owns the cached sums in this workspace.
                unsafe { emit(&message, stream) }
            }
            DeviceRound::Cached { .. } => return Err(Failure::TableShape),
        };
        Ok((result, degree))
    }

    fn scan<'s>(
        &'s self,
        step: &impl Slots<&'s DeviceTable<F128>>,
        draws: [*const c_void; MAX_POINT_BITS],
        kind: RamRound,
        status: Handle,
    ) -> Result<Scan, Failure> {
        let RamRound::Address {
            phase_start,
            phase_width,
            bit,
            packed,
        } = kind
        else {
            return Err(Failure::TableShape);
        };
        let address_bits = self.plan.address_bits();
        let log_t = self.tables.trace.log_t();
        let round = phase_start + bit;
        let recent = if matches!(
            RamRound::of(round.wrapping_sub(1), address_bits, log_t),
            Some(RamRound::CachedAddress)
        ) {
            2
        } else {
            usize::from(bit != 0)
        };
        self.scan_step(
            step,
            draws,
            phase_start,
            phase_width,
            bit,
            u32::from(packed),
            recent,
            status,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the packed scan geometry and leased draws"
    )]
    fn scan_step<'s>(
        &'s self,
        step: &impl Slots<&'s DeviceTable<F128>>,
        draws: [*const c_void; MAX_POINT_BITS],
        phase_start: usize,
        phase_width: usize,
        bit: usize,
        pack_mode: u32,
        recent: usize,
        status: Handle,
    ) -> Result<Scan, Failure> {
        let work = |i: Work| step.input(&self.work[i as usize]);
        let cycles = self.plan.cycles();
        let address_bits = self.plan.address_bits();
        let log_t = self.tables.trace.log_t();
        let round = phase_start + bit;
        let new_phase = bit == 0;
        let controls = work(Work::Controls)?;
        let field = |offset: usize| controls.wrapping_byte_add(16 * offset);
        let eq_capacity = self.plan.address_eq_entries();
        let checkpoint_bind = field(2 * eq_capacity);
        let protected_offset = 2 * eq_capacity + CHECKPOINT_BINDS;
        let mut raw = RawHistory::default();
        if let Some([old, inc]) = &self.native {
            raw.native_old = step.input(old)?.addr() as u64;
            raw.native_inc = step.input(inc)?.addr() as u64;
        }
        raw.status = status.addr() as u64;
        let ranges = self.tables.ranges.table();
        let mut p = [0; 25];
        for (slot, name) in [
            (0, Work::Records),
            (1, Work::RankA),
            (2, Work::RankB),
            (3, Work::Tickets),
            (4, Work::Blocks),
            (5, Work::Groups),
            (6, Work::Checkpoints),
            (9, Work::CycleEq),
            (14, Work::Partials),
            (17, Work::Weights),
        ] {
            p[slot] = work(name)?.addr() as u64;
        }
        p[7] = step.input(self.tables.initial.table())?.addr() as u64;
        p[8] = step.input(self.tables.inc)?.addr() as u64;
        p[10] = controls.addr() as u64;
        p[11] = checkpoint_bind.addr() as u64;
        p[12] = field(eq_capacity).addr() as u64;
        p[13] = step.input(self.tables.lift)?.addr() as u64;
        let compact_ports = self.tables.ports.is_some()
            && address_bits <= 30
            && raw.native_old == 0
            && self.tables.compact_weights.is_some();
        if let Some(weights) = self.tables.compact_weights.filter(|_| compact_ports) {
            p[17] = step.input(weights)?.addr() as u64;
        }
        p[23] = step.input(self.tables.trace.table())?.addr() as u64;
        p[24] = work(Work::Representatives)?.addr() as u64;
        let mut n = [0; 13];
        n[0] = cycles as u64;
        n[1] = (self.plan.blocks() - self.plan.groups()) as u64;
        n[2] = self.plan.blocks() as u64;
        n[3] = self.plan.groups() as u64;
        n[4] = self.tables.initial.table().len() as u64;
        n[5] = self.plan.checkpoint_entries() as u64;
        n[6] = self.work[Work::Partials as usize].len() as u64;
        let mut x = [0; 32];
        x[0] = phase_start as u32;
        x[1] = phase_width as u32;
        x[2] = round as u32;
        x[3] = pack_mode;
        x[5] = (log_t / 2) as u32;
        x[6] = (phase_start / 2) as u32;
        x[7] = recent as u32;
        x[8] = (round / 2) as u32;
        x[9] = self.plan.blocks().min(MAX_BLOCKS) as u32;
        x[19] = protected_offset as u32;
        x[20] = (2 * ranges.len()) as u32;
        x[21] = u32::try_from(step.index()).map_err(|_| Failure::TableShape)?;
        x[22] = u32::from(compact_ports);
        x[24] = address_bits as u32;
        let args = RamArgs {
            p,
            n,
            x,
            suffix_mass: [0, 0],
            ports: self
                .tables
                .ports
                .as_ref()
                .map(|ports| ports.address_args(step, cycles))
                .transpose()?
                .unwrap_or_default(),
            port_cycle: Default::default(),
        };
        Ok(Scan {
            args,
            raw,
            controls: ControlArgs {
                draws,
                phase_eq: controls.cast_mut(),
                address_eq: field(eq_capacity).cast_mut(),
                binds: checkpoint_bind.cast_mut(),
                protection: field(protected_offset).cast_mut(),
                ranges: step.input(ranges)?,
                gamma: step.input(self.tables.gamma)?,
                q: ptr::without_provenance(args.ports.q as usize),
                phase: phase_start as u32,
                round: round as u32,
                recent: recent as u32,
                ranges_count: ranges.len() as u32,
                new_phase: u32::from(new_phase),
                address_bits: address_bits as u32,
            },
        })
    }
}

#[repr(C)]
struct ControlArgs {
    draws: [*const c_void; MAX_POINT_BITS],
    phase_eq: Handle,
    address_eq: Handle,
    binds: Handle,
    protection: Handle,
    ranges: *const c_void,
    gamma: *const c_void,
    q: *const c_void,
    phase: u32,
    round: u32,
    recent: u32,
    ranges_count: u32,
    new_phase: u32,
    address_bits: u32,
}

#[repr(C)]
struct MessageArgs {
    partials: *const c_void,
    state: Handle,
    previous: *const c_void,
    coefficient: *const c_void,
    out: Handle,
    initial_claim: [u64; 2],
    status: Handle,
    grid: u32,
    mode: u32,
    q: *const c_void,
    round: u32,
    pad: u32,
}

#[repr(C)]
struct Scan {
    args: RamArgs,
    raw: RawHistory,
    controls: ControlArgs,
}

const _: () = assert!(size_of::<Scan>() == 1848 && size_of::<MessageArgs>() == 88);

impl Scan {
    /// # Safety
    /// All pointers must hold the declared capacities through stream completion.
    unsafe fn enqueue(mut self, stream: Handle) -> Status {
        // SAFETY: each descriptor references the caller's stream-ordered leases.
        unsafe {
            if self.controls.round == 0 {
                let status = scan_launch(&self, ScanKernel::Entries, stream);
                if status != SUCCESS {
                    return status;
                }
            }
            if self.controls.new_phase != 0 {
                let status = self.prepare_phase(stream);
                if status != SUCCESS {
                    return status;
                }
            } else {
                // Direct-record radix passes leave sorted records in `p[1]` when
                // `passes > 0` (or `p[0]` when `passes == 0` and occupied).
                let end = self.controls.phase + self.args.x[1];
                let passes = RadixSort::new(self.args.x[24], end).passes();
                self.args.x[30] = passes;
                if !passes.is_multiple_of(2) {
                    self.args.p.swap(1, 2);
                }
            }
            let status = build_controls(&self.controls, stream);
            if status != SUCCESS {
                return status;
            }
            scan_launch(&self, ScanKernel::Scan, stream)
        }
    }

    /// # Safety
    /// All pointers must hold the declared capacities through stream completion.
    unsafe fn prepare_phase(&mut self, stream: Handle) -> Status {
        let end = self.controls.phase + self.args.x[1];
        let passes = RadixSort::new(self.args.x[24], end).steps();
        self.args.x[30] = passes.len() as u32;
        for (pass, (shift, width)) in passes.enumerate() {
            self.args.x[4] = shift;
            self.args.x[28] = width;
            self.args.x[29] = pass as u32;
            for kind in [ScanKernel::Counts, ScanKernel::Prefix, ScanKernel::Scatter] {
                // SAFETY: the scaled histogram fits the checkpoint table, and
                // both rank banks hold all trace entries.
                let status = unsafe { scan_launch(self, kind, stream) };
                if status != SUCCESS {
                    return status;
                }
            }
            self.args.p.swap(1, 2);
        }
        for kind in [
            ScanKernel::Blocks,
            ScanKernel::Deltas,
            ScanKernel::Checkpoints,
        ] {
            // SAFETY: the geometry bounds every phase's checkpoints and descriptors.
            let status = unsafe { scan_launch(self, kind, stream) };
            if status != SUCCESS {
                return status;
            }
        }
        SUCCESS
    }
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum ScanKernel {
    Entries = 0,
    Counts = 1,
    Prefix = 2,
    Scatter = 3,
    Blocks = 4,
    Deltas = 5,
    Checkpoints = 6,
    Scan = 7,
    PortWrites = 11,
}

#[cfg(feature = "cuda")]
mod launches {
    use super::{ControlArgs, Handle, MessageArgs, Scan, ScanKernel, Status};
    use crate::device::telemetry;

    mod raw {
        use super::{ControlArgs, Handle, MessageArgs, Scan, Status};

        extern "C" {
            pub(super) fn bjg_ram_address_stage(
                args: *const Scan,
                kind: u32,
                stream: Handle,
            ) -> Status;
            pub(super) fn bjg_ram_address_controls(
                args: *const ControlArgs,
                stream: Handle,
            ) -> Status;
            pub(super) fn bjg_ram_address_message(
                args: *const MessageArgs,
                stream: Handle,
            ) -> Status;
        }
    }

    pub(super) unsafe fn build_controls(args: &ControlArgs, stream: Handle) -> Status {
        telemetry::called("bjg_ram_address_controls");
        // SAFETY: the caller holds the stream-ordered leases.
        unsafe { raw::bjg_ram_address_controls(args, stream) }
    }

    pub(super) unsafe fn scan_launch(args: &Scan, kind: ScanKernel, stream: Handle) -> Status {
        // SAFETY: the caller holds the stream-ordered leases.
        unsafe { raw::bjg_ram_address_stage(args, kind as u32, stream) }
    }

    pub(super) unsafe fn emit(args: &MessageArgs, stream: Handle) -> Status {
        telemetry::called("bjg_ram_address_message");
        // SAFETY: the caller holds the stream-ordered leases.
        unsafe { raw::bjg_ram_address_message(args, stream) }
    }
}

#[cfg(not(feature = "cuda"))]
mod launches {
    use super::{ControlArgs, Handle, MessageArgs, Scan, ScanKernel, Status};
    use crate::device::ffi::ERROR_NO_DEVICE;

    pub(super) unsafe fn build_controls(_: &ControlArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }

    pub(super) unsafe fn scan_launch(_: &Scan, kind: ScanKernel, _: Handle) -> Status {
        let _ = kind as u32;
        ERROR_NO_DEVICE
    }

    pub(super) unsafe fn emit(_: &MessageArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
}

use launches::{build_controls, emit, scan_launch};

// keep: (c) reads and zero-delta writers can cross a radix chunk together
#[test]
fn occupied_address_plan_prices_every_chronological_slot() -> Result<(), ScheduleError> {
    let mut shape = Shape::new(12, 1, Vec::new());
    let counts = RamPortCounts {
        occurrences: 2,
        writers: 1,
        cycles: 1,
        groups: 1,
        writer_groups: 1,
        families: 1,
        writer_families: 1,
        protected: true,
    };
    let layout = AddressLayout::declare_with_ports(&mut shape, 12, 11, 0..=0, counts)?;
    for slot in [Work::Records, Work::RankA, Work::RankB] {
        assert_eq!(layout.sizes[slot as usize], 2050);
    }
    assert_eq!(layout.plan.blocks(), 4);
    assert_eq!(layout.sizes[Work::Weights as usize], 1);
    assert!(AddressLayout::declare_with_ports(
        &mut shape,
        31,
        11,
        0..=0,
        RamPortCounts {
            occurrences: 1 << 31,
            ..counts
        }
    )
    .is_err());
    Ok(())
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;

// keep: (b) capacity padding must not add radix chunks or change family slots.
#[test]
fn occupied_address_scan_uses_live_chunks() -> Result<(), ScheduleError> {
    let mut shape = Shape::new(12, 1, Vec::new());
    let capacity = RamPortCounts {
        occurrences: 8192,
        writers: 4096,
        cycles: 4096,
        groups: 4096,
        writer_groups: 2048,
        families: 2,
        writer_families: 1,
        protected: true,
    };
    let layout = AddressLayout::declare_with_ports(&mut shape, 12, 11, 0..=0, capacity)?;
    let live = RamPortCounts {
        occurrences: 4,
        writers: 2,
        cycles: 2,
        groups: 2,
        writer_groups: 1,
        ..capacity
    };
    let (plan, sizes) = layout.active(live)?;
    assert_eq!(plan.entries(), 4096 + 6);
    assert!(plan.entry_chunks() < layout.plan.entry_chunks());
    assert_eq!(
        sizes[Work::Partials as usize],
        PARTIAL_STRIDE * plan.blocks()
    );
    assert!(layout
        .active(RamPortCounts {
            families: 1,
            ..live
        })
        .is_err());
    assert!(layout
        .active(RamPortCounts {
            writers: 4098,
            ..capacity
        })
        .is_err());
    Ok(())
}

// keep: (c) every radix pass must fit the checkpoint bank, including T26/R31.
#[test]
fn radix_passes_fit_checkpoints() -> Result<(), CudaError> {
    use super::allocation::{ADDRESS_BITS, BLOCK_ENTRIES, PHASE_BITS, PHASE_CELLS};
    for bits in 1..=ADDRESS_BITS {
        for log in [1, 12, 13, 26, 31] {
            let plan = RamAllocationPlan::with_ports(1 << log, bits, 0, RamPortCounts::default())?;
            assert_eq!(plan.checkpoint_entries(), plan.blocks() * PHASE_CELLS);
            assert!(plan.checkpoint_entries() > plan.groups());
            for phase in (0..bits).step_by(PHASE_BITS) {
                let end = (phase + PHASE_BITS).min(bits) as u32;
                let sort = RadixSort::new(bits as u32, end);
                let mut next = end;
                for (shift, width) in sort.steps() {
                    assert_eq!(next, shift);
                    assert!(width <= 10);
                    assert!(
                        (1 << width) * (plan.cycles().div_ceil(BLOCK_ENTRIES) + 1)
                            <= 4 * plan.checkpoint_entries()
                    );
                    next += width;
                }
                assert_eq!(next, bits as u32);
                if bits <= 20 {
                    assert_eq!(sort.passes(), u32::from(end < bits as u32));
                }
            }
        }
    }
    Ok(())
}
