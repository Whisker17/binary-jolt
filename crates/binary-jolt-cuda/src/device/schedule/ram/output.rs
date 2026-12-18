//! The folded `ram_output_check` producer: `Σ_k eq(τ, k) M(k) D(k)` over the
//! address bits, low bit first. `M` is the output window `[start, end)` and `D`
//! the lifted final word, with the window's I/O word removed inside it. The one
//! output is the lifted final word at the bound point, `D(r)` plus the window's
//! lifted I/O words at `r`.

use std::ffi::c_void;
use std::ops::Range;

use binary_jolt_transcript::schedule::Failure;
use jolt_field::F128;

use super::ports::Built;
use super::{
    point_fields, point_launch, point_lo_bits, producer, state, Kind, Launch, Member, PairCore,
    PairRegions, PairSource, RamInitial, RamPlan, RamTrace, SourceArgs, State, WordsArgs,
    MAX_POINT_BITS, OUTPUT,
};
use crate::device::ffi::{bjg_ram_final_words, cuda_memset_async, SUCCESS};
use crate::device::schedule::outer::{Slots, Table};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext, TableId};

/// Forms the final RAM from initial words, native stores and chronological port deltas.
pub(crate) fn reconstruct_words(
    ctx: &ProofContext,
    id: TableId<F128>,
    trace: &RamTrace,
    initial: &RamInitial,
    inc: &DeviceTable<u64>,
    ports: Option<&Built>,
) -> Result<DeviceTable<F128>, ScheduleError> {
    let bits = trace.address_bits();
    let entries = 1_usize << bits;
    if bits != initial.address_bits()
        || inc.len() != 1_usize << trace.log_t()
        || trace.table().len() != inc.len() / 2
    {
        return Err(ScheduleError::at(0, Failure::TableShape));
    }
    let words = ctx.reserve(id, entries / 2)?;
    let ordered_inc = inc.ordered_fields();
    ctx.launch(
        "bjg_ram_final_words",
        [&words, trace.table(), initial.table(), &ordered_inc].into_iter(),
        |stream| {
            // SAFETY: the leases cover the output, initial pairs and trace.
            // The kernel checks every address before writing.
            unsafe {
                let status = cuda_memset_async(words.device_mut(), 0, entries * 8, stream);
                if status != SUCCESS {
                    return status;
                }
                bjg_ram_final_words(
                    words.device_mut(),
                    trace.table().device().cast(),
                    inc.device().cast(),
                    initial.table().device(),
                    inc.len() as u64,
                    initial.table().len() as u64,
                    entries as u64,
                    stream,
                )
            }
        },
    )?;
    if let Some(ports) = ports {
        ports.apply(ctx, trace, &words)?;
    }
    Ok(words.into_read_only())
}

/// The output check over `address_bits` address variables, alone in a
/// schedule that draws the batching coefficient first.
pub fn output_member(address_bits: usize) -> Member {
    Member {
        kind: Kind::Output,
        coefficient: 0,
        point: 0,
        address_bits: 0,
        first: 0,
        rounds: address_bits,
    }
}

/// Device storage of a folded output check.
#[derive(Clone)]
pub struct OutputTables<'a> {
    /// Bank `a`, `[M, D]`, with the first of [`super::bank_fields`] fields per column.
    pub a: [&'a DeviceTable<F128>; 2],
    /// Bank `b`, with the second of [`super::bank_fields`] fields per column.
    pub b: [&'a DeviceTable<F128>; 2],
    /// `τ`, one field per address bit.
    pub tau: &'a DeviceTable<F128>,
    /// The table of [`super::suffix_equality`] at `τ`.
    pub eq: &'a DeviceTable<F128>,
    /// [`super::SCRATCH_FIELDS`] fields this run owns.
    pub scratch: &'a DeviceTable<F128>,
    /// The `2^address_bits` final words, two per field, low first.
    pub words: &'a DeviceTable<F128>,
    /// The window's I/O words, packed alike.
    pub io: &'a DeviceTable<F128>,
    /// The 64 bit-lift weights.
    pub lift: &'a DeviceTable<F128>,
    /// [`super::point_fields`] fields the terminal writes the bound point's table into.
    pub table: &'a DeviceTable<F128>,
    /// The output window.
    pub window: Range<u64>,
}

/// The source regions of an output check.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OutputRegions<T> {
    pub(crate) words: T,
    pub(crate) io: T,
    pub(crate) lift: T,
    pub(crate) table: T,
    pub(crate) window: [u64; 2],
}

impl<T: Table> OutputRegions<T> {
    pub(super) fn regions(&self) -> Vec<T> {
        vec![self.words, self.io, self.lift, self.table]
    }

    /// Whether the words cover the address space, the window lies in it with
    /// its I/O words, and the point table fits `rounds` bits.
    pub(super) fn valid(&self, rounds: usize) -> bool {
        let entries = 1u64 << rounds.min(63);
        let [start, end] = self.window;
        let fields = |table: T| table.region().fields as u64;
        rounds <= MAX_POINT_BITS
            && 2 * fields(self.words) >= entries
            && start <= end
            && end <= entries
            && 2 * fields(self.io) >= end - start
            && fields(self.lift) == 64
            && self.table.region().fields >= point_fields(rounds)
    }

    pub(super) fn decode(
        &self,
        step: &impl Slots<T>,
        rounds: usize,
    ) -> Result<SourceArgs, Failure> {
        let [start, end] = self.window;
        Ok(SourceArgs {
            ports: Default::default(),
            words: step.input(self.words)?,
            extra: step.input(self.io)?,
            weights: step.input(self.lift)?,
            chunks: std::ptr::null(),
            entries: 1 << rounds,
            start,
            end,
            point_lo: 0,
            kind: OUTPUT,
            point_bits: 0,
            pad: 0,
        })
    }

    /// The point table at the bound point, the rounds' `challenges`, then
    /// the window's lifted I/O words at it, summed into the scratch's base field.
    pub(super) fn terminal(
        &self,
        step: &impl Slots<T>,
        scratch: *const c_void,
        challenges: &[usize],
    ) -> Result<Vec<Launch>, Failure> {
        let rounds = challenges.len();
        let table = step.input(self.table)?;
        let point = point_launch(step, challenges.iter().copied(), table)?;
        let [start, end] = self.window;
        let words = WordsArgs {
            words: step.input(self.io)?,
            weights: step.input(self.lift)?,
            table,
            scratch,
            dest: state(scratch, State::Base),
            count: end - start,
            start,
            point_lo: point_lo_bits(rounds) as u32,
            dense: 1,
            point_bits: rounds as u32,
            pad: 0,
        };
        Ok(vec![Launch::Point(point), Launch::Words(words)])
    }
}

/// The folded `ram_output_check` producer.
pub struct FoldedOutput<'a> {
    core: PairCore<'a, &'a DeviceTable<F128>>,
    inputs: Vec<&'a DeviceTable<F128>>,
}

impl<'a> FoldedOutput<'a> {
    /// `windows` are [`super::suffix_windows`] of the plan's rounds. Every table
    /// must occupy its own device range; the banks, scratch and point table must
    /// be writable.
    pub fn new(
        plan: &'a RamPlan,
        tables: OutputTables<'a>,
        windows: Vec<[usize; 4]>,
    ) -> Result<Self, ScheduleError> {
        let (core, inputs) = output_core(plan, tables, windows)?;
        Ok(Self { core, inputs })
    }
}

/// The output core over `tables`, with every table it leases.
#[expect(clippy::type_complexity, reason = "the core and its leases")]
fn output_core<'a>(
    plan: &'a RamPlan,
    tables: OutputTables<'a>,
    windows: Vec<[usize; 4]>,
) -> Result<
    (
        PairCore<'a, &'a DeviceTable<F128>>,
        Vec<&'a DeviceTable<F128>>,
    ),
    ScheduleError,
> {
    let regions = PairRegions {
        a: tables.a,
        b: tables.b,
        point: tables.tau,
        eq: tables.eq,
        scratch: tables.scratch,
    };
    let source = OutputRegions {
        words: tables.words,
        io: tables.io,
        lift: tables.lift,
        table: tables.table,
        window: [tables.window.start, tables.window.end],
    };
    let core = PairCore::new(plan, regions, PairSource::Output(source), windows)?;
    let inputs = core.regions();
    Ok((core, inputs))
}

producer!(FoldedOutput);

/// Packs `u64` words two per field, low first.
pub fn pack_words(words: &[u64]) -> Vec<F128> {
    words
        .chunks(2)
        .map(|pair| {
            let high = pair.get(1).copied().unwrap_or(0);
            F128::from_raw(u128::from(high) << 64 | u128::from(pair[0]))
        })
        .collect()
}
