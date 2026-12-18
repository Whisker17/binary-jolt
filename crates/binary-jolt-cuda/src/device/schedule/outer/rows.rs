//! The folded one-lane row rounds of `spartan.outer` over `cuda/outer/first.cuh`,
//! and its first [`DECODED_CYCLES`] cycle rounds. Each round reads its bound
//! challenges, the batching coefficient and `tau` from device memory. No row
//! round writes a bank: the decoded cycle rounds read the lane words again at
//! the full row point, and the last of them writes [`OuterTables::a`] at half
//! the cycles. The rounds run in the folded stream ahead of
//! [`FoldedOuter`](super::FoldedOuter)'s fused cycle rounds without a host wait.

use std::ffi::c_void;
use std::ptr;

use rayon::prelude::*;

use binary_jolt_kernels::outer::lane_rows::{IrregularRows, IRREGULAR};
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::stages::spartan::lane::LANE_ROW_VARIABLES;
use jolt_field::F128;

use super::{
    cycle_message, disjoint, extend_equality, launch_all, launch_blocks, running_scalar,
    window_fits, windows_fit, Cuda, CyclePrefix, Kernels, Launch, MessageArgs, OuterPlan,
    OuterRegions, OuterStep, OuterTables, Region, Slots, Table, DECODED_CYCLES, DEGREE, MAX_BLOCKS,
    SCRATCH_FIELDS, THREADS,
};
use crate::device::schedule::{Producer, ProducerStep, ScheduleError};
use crate::device::{DeviceTable, ProofContext, TableId};

/// Rows of one lane per cycle.
const LANE_ROWS: usize = 1 << LANE_ROW_VARIABLES;
/// Fields of one irregular cycle's patch: its index in the low limb, then the 64
/// field rows of `A`, `B′` and `C″`.
pub const ROW_PATCH_FIELDS: usize = 1 + 3 * LANE_ROWS;
/// Blocks of the patch grid; their partials follow the cycle grid's.
pub const PATCH_BLOCKS: usize = 64;
/// Blocks of the cycle grid, so both grids' partials fit the scratch.
pub const ROW_BLOCKS: usize = MAX_BLOCKS - PATCH_BLOCKS;

/// `PackedEq` in `cuda/outer/packed.cu`.
#[repr(C)]
pub(crate) struct RowEq {
    pub(crate) eq: *const c_void,
    pub(crate) eq_len: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) hi_len: u64,
    pub(crate) lo_bits: u32,
    reserved: u32,
}

/// `OuterRowArgs` in `cuda/outer/first.cuh`.
#[repr(C)]
pub(crate) struct RowArgs {
    pub(crate) words: *const c_void,
    pub(crate) flags: *const c_void,
    pub(crate) patches: *const c_void,
    pub(crate) tau: *const c_void,
    pub(crate) bound: [*const c_void; LANE_ROW_VARIABLES - 1],
    pub(crate) eq: RowEq,
    pub(crate) partials: *const c_void,
    pub(crate) cycles: u64,
    pub(crate) patch_count: u64,
    pub(crate) round: u32,
    pub(crate) blocks: u32,
    pub(crate) patch_blocks: u32,
    pub(crate) resident_words: u32,
}

/// `OuterDecodeArgs` in `cuda/outer/first.cuh`.
#[repr(C)]
pub(crate) struct DecodeArgs {
    pub(crate) words: *const c_void,
    pub(crate) flags: *const c_void,
    pub(crate) patches: *const c_void,
    pub(crate) bound: [*const c_void; LANE_ROW_VARIABLES],
    pub(crate) challenge: *const c_void,
    pub(crate) eq: RowEq,
    pub(crate) partials: *const c_void,
    pub(crate) out: [*const c_void; 3],
    pub(crate) cycles: u64,
    pub(crate) patch_count: u64,
    pub(crate) pairs: u64,
    pub(crate) cycle: u32,
    pub(crate) blocks: u32,
    pub(crate) resident_words: u32,
    reserved: u32,
}

const _: () = assert!(size_of::<RowEq>() == 48);
const _: () = assert!(size_of::<RowArgs>() == 160);
const _: () = assert!(size_of::<DecodeArgs>() == 200);

/// Fields of the row inputs at `log_t` with `patches` irregular cycles:
/// `[cycles, words, flags, patches]`. The words are `[A, B′, C″]` per cycle, two
/// to a field; the flags one byte per cycle, sixteen to a field.
pub fn row_fields(log_t: usize, patches: usize) -> Option<[usize; 4]> {
    let cycles = 1usize.checked_shl(u32::try_from(log_t).ok()?)?;
    Some([
        cycles,
        cycles.checked_mul(3)?.div_ceil(2),
        cycles.div_ceil(16),
        patches.checked_mul(ROW_PATCH_FIELDS)?,
    ])
}

/// A handle [`RowPatches`] makes read-only once it holds the admitted values.
pub(crate) trait Seal {
    fn seal(self) -> Self;
}

impl Seal for DeviceTable<F128> {
    fn seal(self) -> Self {
        self.into_read_only()
    }
}

/// The checked flags and patches of the row rounds. Two patches of the same
/// cycle would race, and a patch of a regular cycle would add to that cycle
/// and overwrite its columns. Both tables stay read-only while the producer
/// uses them.
#[derive(Clone, Copy, Debug)]
pub struct RowPatches<T = DeviceTable<F128>> {
    flags: T,
    patches: T,
    cycles: usize,
    count: usize,
    resident_words: bool,
}

impl RowPatches {
    /// Seals the flags and exact field-row patches produced together on device.
    ///
    /// # Safety
    /// The device producer must have initialized the first `cycles` flag bytes
    /// and written the `count` patches in strictly increasing order, one for
    /// each cycle flagged `IRREGULAR` and no others.
    /// For every regular cycle it must check `A & B == C` and that the
    /// right-key correction cancels the C correction. It may omit the words
    /// `[A, B]` only for a cycle whose whole lane is zero and flagged `LANE_ZERO`.
    /// A constant-operand flag must certify that the corresponding lane is
    /// identically zero or one, including the right-key correction for B.
    pub(crate) unsafe fn on_device(
        flags: DeviceTable<F128>,
        patches: DeviceTable<F128>,
        cycles: usize,
        count: usize,
    ) -> Result<Self, ScheduleError> {
        if flags.len() < cycles.div_ceil(16)
            || count > cycles
            || count > patches.len() / ROW_PATCH_FIELDS
            || !flags.ctx.same_context(&patches.ctx)
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        Ok(Self {
            flags: flags.seal(),
            patches: patches.seal(),
            cycles,
            count,
            resident_words: true,
        })
    }

    /// Checks the flag byte of every cycle against the `irregular` rows, then
    /// uploads them into the planned flag and patch tables `ids`, of the sizes
    /// [`row_fields`] gives. The flag bytes go through the pinned upload slots
    /// as they are, since sixteen to a field low first is their memory order.
    /// The copies block, so call this at preparation.
    pub fn upload(
        ctx: &ProofContext,
        [flag_id, patch_id]: [TableId<F128>; 2],
        flags: &[u8],
        irregular: &[IrregularRows],
    ) -> Result<Self, ScheduleError> {
        Self::admit(flags, irregular, |flags, patches| {
            let flag_table = ctx.reserve(flag_id, flags.len().div_ceil(16))?;
            ctx.stage_table(&flag_table, flags)?;
            Ok([flag_table, DeviceTable::from_host(ctx, patch_id, patches)?])
        })
    }
}

#[cfg(test)]
#[path = "lookup_tests.rs"]
mod lookup_tests;

/// The flags packed sixteen to a field, low byte first: the bytes of the flag
/// table as [`RowPatches::upload`] stages them.
#[cfg(test)]
pub(crate) fn packed_flags(flags: &[u8]) -> Vec<F128> {
    flags
        .chunks(16)
        .map(|bytes| {
            let low_first = bytes.iter().rev();
            F128::from_raw(low_first.fold(0, |field, &byte| field << 8 | u128::from(byte)))
        })
        .collect()
}

impl<T> RowPatches<T> {
    /// Requires exactly one patch, of 64 rows per lane, for each cycle flagged
    /// [`IRREGULAR`] and no other bit, in increasing cycle order. Only then does
    /// it hand `upload` the flag bytes and the packed patches, and it seals the
    /// tables `upload` returns: the flags, sixteen bytes to a field, then the
    /// patches.
    pub(crate) fn admit(
        flags: &[u8],
        irregular: &[IrregularRows],
        upload: impl FnOnce(&[u8], &[F128]) -> Result<[T; 2], ScheduleError>,
    ) -> Result<Self, ScheduleError>
    where
        T: Seal,
    {
        let flagged: usize = flags
            .par_chunks(1 << 16)
            .map(|chunk| chunk.iter().filter(|&&flag| flag & IRREGULAR != 0).count())
            .sum();
        let admitted = flagged == irregular.len()
            && Self::valid_patches(flags.len(), irregular)
            && irregular
                .iter()
                .all(|(cycle, _)| flags.get(*cycle) == Some(&IRREGULAR));
        if !admitted {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let fields = Self::pack(irregular);
        let [flag_table, patch_table] = upload(flags, &fields)?.map(Seal::seal);
        Ok(Self {
            flags: flag_table,
            patches: patch_table,
            cycles: flags.len(),
            count: irregular.len(),
            resident_words: false,
        })
    }

    fn valid_patches(cycles: usize, irregular: &[IrregularRows]) -> bool {
        irregular.is_sorted_by(|(a, _), (b, _)| a < b)
            && irregular.iter().all(|(cycle, rows)| {
                *cycle < cycles && rows.iter().all(|row| row.len() == LANE_ROWS)
            })
    }

    fn pack(irregular: &[IrregularRows]) -> Vec<F128> {
        let mut fields = Vec::with_capacity(irregular.len() * ROW_PATCH_FIELDS);
        for (cycle, rows) in irregular {
            fields.push(F128::from_raw(*cycle as u128));
            for lane in rows {
                fields.extend_from_slice(lane);
            }
        }
        fields
    }

    /// The flag and patch tables.
    pub(crate) fn tables(&self) -> [T; 2]
    where
        T: Copy,
    {
        [self.flags, self.patches]
    }

    fn by_ref(&self) -> RowPatches<&T> {
        RowPatches {
            flags: &self.flags,
            patches: &self.patches,
            cycles: self.cycles,
            count: self.count,
            resident_words: self.resident_words,
        }
    }
}

/// The device inputs of the row rounds.
#[derive(Clone, Copy)]
pub struct RowTables<'a> {
    /// The uploaded words `[A, B′, C″]` or checked resident words `[A, B′]` of
    /// every cycle. An irregular cycle's words are unread.
    pub words: &'a DeviceTable<F128>,
    /// The checked flag byte of every cycle (`RIGHT_KEY_BIT`, `LESS_THAN`,
    /// `IRREGULAR`) and [`ROW_PATCH_FIELDS`] per irregular cycle.
    pub patches: &'a RowPatches,
    /// The table of [`OuterPlan::row_equality`].
    pub eq: &'a DeviceTable<F128>,
    /// Its `(lo_offset, lo_bits, hi_offset, hi_bits)` over the `log_t` cycle bits.
    pub window: [usize; 4],
}

/// The handles of [`RowTables`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowRegions<T = Region> {
    pub(crate) words: T,
    pub(crate) patches: RowPatches<T>,
    pub(crate) eq: T,
    pub(crate) window: [usize; 4],
}

impl<'a> RowTables<'a> {
    pub(super) fn handles(self) -> RowRegions<&'a DeviceTable<F128>> {
        RowRegions {
            words: self.words,
            patches: self.patches.by_ref(),
            eq: self.eq,
            window: self.window,
        }
    }
}

impl OuterPlan {
    /// The full-cycle split equality of the row rounds: `eq(tau[6..6 + lo_bits])`
    /// then `eq(tau[6 + lo_bits..])`, with its window.
    pub fn row_equality(&self, tau: &[F128]) -> Option<(Vec<F128>, [usize; 4])> {
        let cycles = tau.get(LANE_ROW_VARIABLES..)?;
        (cycles.len() == self.log_t).then_some(())?;
        let (lo, hi) = cycles.split_at(cycles.len() / 2);
        let hi_offset = 1usize << lo.len();
        let mut table = Vec::with_capacity(hi_offset + (1usize << hi.len()));
        extend_equality(&mut table, lo);
        extend_equality(&mut table, hi);
        Some((table, [0, lo.len(), hi_offset, hi.len()]))
    }
}

/// The checked row and decoded-cycle launches of a plan over fixed tables.
pub(crate) struct RowCore<'a, T> {
    plan: &'a OuterPlan,
    prefix: CyclePrefix,
    outer: OuterRegions<T>,
    rows: RowRegions<T>,
    /// The plan's cycle windows into `outer.eq`.
    windows: Vec<[usize; 4]>,
}

impl<'a, T: Table> RowCore<'a, T> {
    /// Refuses read-only banks or scratch, patches checked over another cycle
    /// count, short inputs, banks or scratch, a window that is not the full cycle
    /// split, a cycle equality table short of the plan's windows, and any two
    /// overlapping regions.
    pub(crate) fn new(
        plan: &'a OuterPlan,
        outer: OuterRegions<T>,
        rows: RowRegions<T>,
    ) -> Result<Self, ScheduleError> {
        Self::for_prefix(plan, outer, rows, CyclePrefix(plan.cycle_count()?))
    }

    pub(super) fn for_prefix(
        plan: &'a OuterPlan,
        outer: OuterRegions<T>,
        rows: RowRegions<T>,
        prefix: CyclePrefix,
    ) -> Result<Self, ScheduleError> {
        let [flag_table, patch_table] = rows.patches.tables();
        let windows = plan.cycle_windows();
        let sized = row_fields(prefix.log_t(), rows.patches.count).is_some_and(
            |[cycles, words, flags, patches]| {
                let words = if rows.patches.resident_words {
                    cycles
                } else {
                    words
                };
                rows.patches.cycles == cycles
                    && outer.sized(prefix.log_t())
                    && rows.words.region().fields >= words
                    && flag_table.region().fields >= flags
                    && patch_table.region().fields >= patches
            },
        );
        let regions = outer
            .all()
            .chain([rows.words, flag_table, patch_table, rows.eq]);
        let valid = sized
            && outer.writable()
            && outer.scratch.region().fields >= SCRATCH_FIELDS
            && outer.tau.region().fields == LANE_ROW_VARIABLES + plan.log_t
            && window_fits(rows.eq.region().fields, rows.window, plan.log_t)
            && windows_fit(plan.log_t, outer.eq.region().fields, &windows)
            && disjoint(regions.map(Table::region));
        valid
            .then_some(Self {
                plan,
                prefix,
                outer,
                rows,
                windows,
            })
            .ok_or(ScheduleError::at(0, Failure::TableShape))
    }

    /// Enqueues the row or decode kernels and the kernel that reduces their
    /// partials into a message. Every draw and table comes from the step.
    pub(crate) fn enqueue<S: Slots<T>>(
        &self,
        step: &S,
        kernels: &impl Kernels,
    ) -> Result<(i32, u8), Failure> {
        match self.plan.step_for(step.index(), step.op())? {
            OuterStep::Row { round } => self.row(step, kernels, round),
            OuterStep::Cycle { cycle, bind } if cycle < DECODED_CYCLES => {
                self.decode(step, kernels, cycle, bind)
            }
            _ => Err(Failure::TableShape),
        }
    }

    fn row<S: Slots<T>>(
        &self,
        step: &S,
        kernels: &impl Kernels,
        round: usize,
    ) -> Result<(i32, u8), Failure> {
        let mut bound = [ptr::null(); LANE_ROW_VARIABLES - 1];
        for (k, pointer) in bound.iter_mut().take(round).enumerate() {
            *pointer = step.draw(k + 1)?;
        }
        let coefficient = step.draw(0)?;
        let (out, stream) = step.destination();
        let (outer, rows) = (&self.outer, &self.rows);
        let [lo_offset, lo_bits, hi_offset, hi_bits] = rows.window;
        let cycles = self.prefix.0 as u64;
        let blocks = launch_blocks(cycles, lo_bits, ROW_BLOCKS);
        let patch_count = rows.patches.count as u64;
        let patch_blocks = patch_count.div_ceil(THREADS).min(PATCH_BLOCKS as u64) as u32;
        let tau = step.input(outer.tau)?;
        let scratch = step.input(outer.scratch)?;
        let [flags, patches] = rows.patches.tables();
        let args = RowArgs {
            words: step.input(rows.words)?,
            flags: step.input(flags)?,
            patches: step.input(patches)?,
            tau,
            bound,
            eq: RowEq {
                eq: step.input(rows.eq)?,
                eq_len: rows.eq.region().fields as u64,
                lo_offset: lo_offset as u64,
                hi_offset: hi_offset as u64,
                hi_len: 1 << hi_bits,
                lo_bits: lo_bits as u32,
                reserved: 0,
            },
            partials: scratch,
            cycles,
            patch_count,
            round: round as u32,
            blocks,
            patch_blocks,
            resident_words: u32::from(rows.patches.resident_words),
        };
        let mut last = [ptr::null(); 8];
        last[0] = round.checked_sub(1).map_or(ptr::null(), |k| bound[k]);
        let message = MessageArgs {
            partials: scratch,
            coefficient,
            tau,
            scalar: running_scalar(scratch),
            out: out.cast_const(),
            bound: last,
            first_bound: round.saturating_sub(1) as u32,
            bound_count: u32::from(round > 0),
            coordinate: round as u32,
            reset: u32::from(round == 0),
            blocks: u64::from(blocks + patch_blocks),
        };
        let launches = [Launch::Rows(&args), Launch::Message(&message)];
        // SAFETY: every table address is a leased input whose length and
        // disjointness `new` checked, `RowPatches` admitted one patch per
        // irregular cycle, the draws are this step's challenge slots and `out`
        // holds a round's message.
        Ok((
            unsafe { launch_all(kernels, stream, &launches) },
            DEGREE as u8,
        ))
    }

    /// Cycle round `cycle` (0 or 1) at the full row point. Round 1 binds draw
    /// `bind` into pairs of cycles, and the last decoded round writes bank `a`.
    fn decode<S: Slots<T>>(
        &self,
        step: &S,
        kernels: &impl Kernels,
        cycle: usize,
        bind: usize,
    ) -> Result<(i32, u8), Failure> {
        let (outer, rows, log_t) = (&self.outer, &self.rows, self.plan.log_t);
        let [lo_offset, lo_bits, hi_offset, hi_bits] =
            *self.windows.get(cycle).ok_or(Failure::TableShape)?;
        let mut bound = [ptr::null(); LANE_ROW_VARIABLES];
        for (k, pointer) in bound.iter_mut().enumerate() {
            *pointer = step.draw(k + 1)?;
        }
        let challenge = match cycle {
            0 => ptr::null(),
            _ => step.draw(bind)?,
        };
        let out = if cycle + 1 == log_t.min(DECODED_CYCLES) {
            outer.bank(step, true)?
        } else {
            [ptr::null(); 3]
        };
        let scratch = step.input(outer.scratch)?;
        let [flags, patches] = rows.patches.tables();
        let pairs = self.prefix.pairs(cycle);
        let blocks = launch_blocks(pairs, lo_bits, MAX_BLOCKS);
        let args = DecodeArgs {
            words: step.input(rows.words)?,
            flags: step.input(flags)?,
            patches: step.input(patches)?,
            bound,
            challenge,
            eq: RowEq {
                eq: step.input(outer.eq)?,
                eq_len: outer.eq.region().fields as u64,
                lo_offset: lo_offset as u64,
                hi_offset: hi_offset as u64,
                hi_len: 1 << hi_bits,
                lo_bits: lo_bits as u32,
                reserved: 0,
            },
            partials: scratch,
            out,
            cycles: self.prefix.0 as u64,
            patch_count: rows.patches.count as u64,
            pairs,
            cycle: cycle as u32,
            blocks,
            resident_words: u32::from(rows.patches.resident_words),
            reserved: 0,
        };
        let message = cycle_message(step, outer.tau, scratch, blocks, cycle, bind)?;
        let (_, stream) = step.destination();
        let launches = [Launch::Decode(&args), Launch::Message(&message)];
        // SAFETY: every table address is a leased input whose length and
        // disjointness `new` checked (bank `a` holds `2 * pairs` fields per
        // column), `RowPatches` admitted one patch per irregular cycle in
        // increasing order, and the draws are this step's challenge slots.
        Ok((
            unsafe { launch_all(kernels, stream, &launches) },
            DEGREE as u8,
        ))
    }
}

/// The row producer of [`FoldedOuter`](super::FoldedOuter): the six row rounds
/// and the decoded cycle rounds over the lane words, flags and patches, leaving
/// bank `a` for the fused cycle rounds.
pub struct FoldedOuterRows<'a> {
    pub(super) core: RowCore<'a, &'a DeviceTable<F128>>,
    tables: Vec<&'a DeviceTable<F128>>,
}

impl<'a> FoldedOuterRows<'a> {
    /// The row inputs and `outer`'s banks, `tau` and scratch must occupy pairwise
    /// disjoint device ranges of the sizes [`row_fields`] gives.
    pub fn new(
        plan: &'a OuterPlan,
        outer: OuterTables<'a>,
        rows: RowTables<'a>,
    ) -> Result<Self, ScheduleError> {
        RowCore::new(plan, outer.handles(), rows.handles()).map(Self::over)
    }

    pub(super) fn over(core: RowCore<'a, &'a DeviceTable<F128>>) -> Self {
        let (outer, rows) = (&core.outer, &core.rows);
        let [flags, patches] = rows.patches.tables();
        let mut tables = vec![rows.words, flags, patches, rows.eq];
        tables.extend(outer.a);
        tables.extend([outer.tau, outer.eq, outer.scratch]);
        Self { core, tables }
    }

    /// Every table the row and decoded rounds read or write: the `row_inputs` of
    /// [`FoldedOuter::new`](super::FoldedOuter::new).
    pub fn tables(&self) -> &[&'a DeviceTable<F128>] {
        &self.tables
    }
}

impl Producer for FoldedOuterRows<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.tables
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        self.core.enqueue(&step, &Cuda)
    }
}
