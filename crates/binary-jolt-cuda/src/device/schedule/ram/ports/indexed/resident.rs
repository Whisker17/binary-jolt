//! Stream-ordered handoff from a single indexed replay to joint Read and Value.

use super::super::{Binding, Pending, PortBinding, PROGRESS_WORDS};
use super::{
    address, invalid, DeviceTable, Handle, HistoryIdentity, IncomingImage, IndexedPorts, Pack,
    ProofContext, RamTrace, ScheduleError, Status, F128,
};
use crate::device::ffi::{cuda_memset_async, SUCCESS};
use crate::device::schedule::ram::joint::{Driver, Program};
use crate::device::schedule::ram::value::{
    setup_halves, suffix_fields as value_fields, value_windows, ValueHalves,
};
use crate::device::schedule::ram::{point_fields, suffix_fields, suffix_windows, writes_a};
use sealed::Native;

type Window = [u32; 4];

#[repr(C)]
#[derive(Clone, Copy)]
struct FoldPlan {
    cycle: [Window; 26],
    output: [Window; 25],
    bank_a: u32,
    halves: ValueHalves,
    cycle_fields: u32,
    output_fields: u32,
    value_fields: u32,
    point_fields: u32,
}

impl FoldPlan {
    fn new(bits: u32, log_t: u32) -> Result<Self, ScheduleError> {
        fn windows<const N: usize>(rounds: u32) -> Result<[Window; N], ScheduleError> {
            let mut table = [Window::default(); N];
            let rows = table.get_mut(..rounds as usize).ok_or_else(invalid)?;
            for (row, window) in rows.iter_mut().zip(suffix_windows(rounds as usize)) {
                *row = window.map(|v| v as u32);
            }
            Ok(table)
        }
        Ok(Self {
            cycle: windows(log_t)?,
            output: windows(bits)?,
            bank_a: (0..26).fold(0, |mask, j| mask | (u32::from(writes_a(j)) << j)),
            halves: setup_halves(&value_windows(log_t as usize), bits as usize),
            cycle_fields: suffix_fields(log_t as usize)? as u32,
            output_fields: suffix_fields(bits as usize)? as u32,
            value_fields: value_fields(log_t as usize)? as u32,
            point_fields: point_fields(bits as usize) as u32,
        })
    }
}

/// The native providers must read the same trace columns that passed replay.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HistoryView {
    pack: Pack,
    rules: u64,
    trace: u64,
    old: u64,
    inc: u64,
    rd: u64,
    initial: u64,
    image: u64,
    prefix: u64,
    address: u64,
    records: u64,
    prefix_fields: u64,
    generation: u64,
    invocation: u64,
    rules_count: u32,
    bits: u32,
    log_t: u32,
    occurrences: u32,
    writers: u32,
    writer_groups: u32,
    folds: FoldPlan,
}
const _: () = assert!(size_of::<HistoryView>() == 2568);

pub struct ResidentBatch<'a> {
    pub expected: HistoryIdentity,
    pub invocation: u64,
    pub incoming: &'a IncomingImage,
    pub trace: &'a RamTrace,
    pub read: &'a Program,
    pub value: &'a Program,
}

// Only native adapters in this crate can implement the submission protocol.
// An external callback must never be able to publish an unwritten projection.
pub(super) mod sealed {
    use super::{DeviceTable, Dispatch, Handle, Status, F128};

    pub trait Native {
        fn tables(&self) -> Vec<&DeviceTable<F128>>;
        fn launch(&self, run: Dispatch<'_>, stream: Handle) -> Option<Status>;
    }
}

pub trait ResidentAdapter: Native {}
impl<T: Native> ResidentAdapter for T {}

pub struct Dispatch<'a> {
    pub history: HistoryView,
    pub progress: Handle,
    pub read: &'a [Driver],
    pub value: &'a Driver,
}

impl IndexedPorts {
    fn view(&self, records: Option<&DeviceTable<u64>>) -> Result<HistoryView, ScheduleError> {
        let h = &self.history;
        let id = h.identity();
        let [old, inc, rd] = h.columns.native();
        let counts = h.retained.plan.counts();
        if counts.groups != h.streams.groups as usize
            || records.is_some() != (counts.groups != 0)
            || records.is_some_and(|r| r.len() != counts.groups || r.is_read_only())
            || self.address.len() != id.address_bits as usize
            || self.address.is_read_only()
        {
            return Err(invalid());
        }
        let narrow = |n| u32::try_from(n).map_err(|_| invalid());
        Ok(HistoryView {
            pack: self.pack(),
            rules: address(&h.retained.rules),
            trace: address(&h.trace),
            old: address(old),
            inc: address(inc),
            rd: address(rd),
            initial: address(&h.initial),
            image: address(&h.retained.final_words),
            prefix: self.prefix.as_ref().map_or(0, address),
            address: address(&self.address),
            records: records.map_or(0, address),
            prefix_fields: self.prefix.as_ref().map_or(0, DeviceTable::len) as u64,
            generation: id.generation,
            invocation: h.invocation(),
            rules_count: narrow(h.retained.plan.recipes().len())?,
            bits: id.address_bits,
            log_t: id.log_t,
            occurrences: narrow(counts.occurrences)?,
            writers: narrow(counts.writers)?,
            writer_groups: narrow(counts.writer_groups)?,
            folds: FoldPlan::new(id.address_bits, id.log_t)?,
        })
    }

    fn resident_tables(&self, records: Option<&DeviceTable<u64>>) -> Vec<DeviceTable<F128>> {
        let h = &self.history;
        let mut leases = self.raw_inputs();
        leases.extend(self.ranks());
        leases.extend(h.columns.native().map(DeviceTable::ordered_fields));
        leases.extend(self.prefix.iter().cloned());
        leases.extend(records.map(DeviceTable::ordered_fields));
        leases.extend([
            h.trace.clone(),
            h.initial.clone(),
            h.retained.final_words.clone(),
            self.rules(),
        ]);
        leases
    }
}

impl ResidentBatch<'_> {
    fn submit(
        &self,
        ctx: &ProofContext,
        source: &IndexedPorts,
        records: Option<&DeviceTable<u64>>,
        progress: &DeviceTable<u64>,
        adapter: &impl ResidentAdapter,
    ) -> Result<[u64; 2], ScheduleError> {
        let history = source.view(records)?;
        let read = self.read.drivers();
        let [value] = self.value.drivers() else {
            return Err(invalid());
        };
        let terminal = [
            read.last().ok_or_else(invalid)?.ops().end as u64,
            value.ops().end as u64,
        ];
        let mut tables = source.resident_tables(records);
        tables.push(progress.ordered_fields());
        let extra = adapter.tables();
        let mut submitted = None;
        ctx.launch(
            "resident RAM Read and Value",
            tables.iter().chain(extra.iter().copied()),
            |stream| {
                // SAFETY: this submission exclusively owns all ten words until drain.
                let status = unsafe {
                    cuda_memset_async(
                        progress.device_mut(),
                        0,
                        PROGRESS_WORDS * size_of::<u64>(),
                        stream,
                    )
                };
                if status != SUCCESS {
                    return status;
                }
                submitted = adapter.launch(
                    Dispatch {
                        history,
                        progress: progress.device_mut(),
                        read,
                        value,
                    },
                    stream,
                );
                submitted.unwrap_or(SUCCESS)
            },
        )?;
        submitted
            .map(|_| terminal)
            .ok_or(ScheduleError::Unsupported {
                op_index: 0,
                op: "resident RAM adapter declined submission",
            })
    }
}

pub(super) fn check_programs(
    actual: [&Program; 2],
    expected: [&Program; 2],
) -> Result<(), ScheduleError> {
    if actual != expected {
        return Err(ScheduleError::ForeignSchedule);
    }
    Ok(())
}

impl PortBinding<'_> {
    /// Enqueue both programs on the proof stream. The caller supplies the
    /// interpreter, register and scratch leases used by the native driver.
    /// A partial submission consumes the binding. Drain with indexed_projection.
    pub fn enqueue_resident(
        &self,
        ctx: &ProofContext,
        batch: ResidentBatch<'_>,
        adapter: &impl ResidentAdapter,
    ) -> Result<(), ScheduleError> {
        let mut slot = self.0.state.lock().map_err(|_| invalid())?;
        let Some((scope, binding)) = slot.as_mut() else {
            return Err(invalid());
        };
        let Binding::Indexed { ports, programs } = binding else {
            return Err(invalid());
        };
        check_programs([batch.read, batch.value], programs.each_ref())?;
        let source = ports.clone();
        if *scope != batch.expected.proof
            || !source
                .history
                .matches_incoming(batch.expected, batch.invocation, batch.incoming)
            || !source.matches_trace(batch.trace)
            || !source.accepts(self.0)
        {
            return Err(invalid());
        }
        let records = self
            .0
            .records
            .map(|id| ctx.reserve(id, self.0.counts.groups))
            .transpose()?;
        let progress = ctx.reserve(self.0.progress, PROGRESS_WORDS)?;
        *binding = Binding::Resident(None);
        drop(slot);
        let terminal = batch.submit(ctx, &source, records.as_ref(), &progress, adapter)?;
        let mut slot = self.0.state.lock().map_err(|_| invalid())?;
        let Some((_, Binding::Resident(projection))) = slot.as_mut() else {
            return Err(invalid());
        };
        *projection = Some(Pending {
            projection: source.projection(records.as_ref()),
            progress: progress.into_read_only(),
            terminal,
        });
        Ok(())
    }
}
