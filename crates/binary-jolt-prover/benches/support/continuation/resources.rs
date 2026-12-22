//! Process memory observations for the serial continuation stream.

use super::{emit, peak_rss, CountingAllocator};
use binary_jolt_arith::{integer::MOpcode, KeccakCall};
use binary_jolt_isa::PortCall;
use binary_jolt_prover::plane::BinaryJoltWitness;
use serde_json::json;
use std::{
    collections::BTreeMap,
    fmt::Debug,
    io::Result as IoResult,
    sync::{
        mpsc::{channel, RecvTimeoutError, Sender},
        Arc, Mutex, PoisonError,
    },
    thread::{self, Builder, JoinHandle, ThreadId},
    time::{Duration, Instant},
};
use tracing::{
    field::{Field, Visit},
    span::{Attributes, Id},
    Event, Subscriber,
};
use tracing_subscriber::{
    layer::{Context, Layer},
    registry::LookupSpan,
};

#[derive(Clone)]
pub(super) struct Resources {
    start: Instant,
    state: Arc<Mutex<State>>,
}

#[derive(Default)]
struct State {
    owners: BTreeMap<String, u64>,
    active: Vec<Active>,
    // The allocator offers 128 independent process-wide peak intervals.
    slots: u128,
}

#[derive(Clone, Copy)]
struct Phase {
    cut: u64,
    name: &'static str,
}

struct Active {
    span: Id,
    thread: ThreadId,
    phase: Phase,
    slot: Option<usize>,
}

#[derive(Default)]
struct Fields {
    chunk: Option<u64>,
    owner: Option<String>,
    bytes: Option<u64>,
    inventory: BTreeMap<&'static str, u64>,
}

impl Visit for Fields {
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "chunk" => self.chunk = Some(value),
            "bytes" => self.bytes = Some(value),
            "retained_bytes" | "weight_bytes" | "pushed_bytes" | "pointer_bytes" | "lane_bytes" => {
                let _ = self.inventory.insert(field.name(), value);
            }
            _ => {}
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "owner" {
            self.owner = Some(value.to_owned());
        }
    }

    fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}
}

#[derive(Clone, Copy)]
struct Cut(u64);

type SamplerThread = (Sender<()>, JoinHandle<()>);

pub(super) struct Sampler(Option<SamplerThread>);

impl Drop for Sampler {
    fn drop(&mut self) {
        if let Some((stop, worker)) = self.0.take() {
            drop(stop);
            let _ = worker.join();
        }
    }
}

pub(crate) fn record_cycles(
    index: usize,
    cycles: usize,
    witness: &BinaryJoltWitness,
) -> super::BenchResult<()> {
    let counts = witness.integer_records().map(|records| records.counts());
    let integer: BTreeMap<_, _> = counts
        .into_iter()
        .flat_map(|counts| MOpcode::ALL.into_iter().zip(counts))
        .map(|(opcode, count)| (format!("{opcode:?}"), count))
        .collect();
    let mut flavours = [0_usize; KeccakCall::ALL.len()];
    for port in witness.port_calls() {
        if let PortCall::Keccak(call) = port.call {
            flavours[call.index()] += 1;
        }
    }
    let calls = flavours.iter().sum::<usize>();
    let keccak: BTreeMap<_, _> = KeccakCall::ALL
        .into_iter()
        .zip(flavours)
        .map(|(flavour, count)| (format!("{flavour:?}"), count))
        .collect();
    let integer_rows = integer.values().sum::<usize>();
    let other_rows = cycles
        .checked_sub(integer_rows + calls)
        .ok_or("family rows exceed executed cycles")?;
    let padding = witness
        .cycle_count()
        .checked_sub(cycles)
        .ok_or("executed cycles exceed proof domain")?;
    emit(json!({
        "kind": "cycle_composition",
        "index": index,
        "cycles": cycles,
        "trace_rows": witness.cycle_count(),
        "padding": padding,
        "base_and_other": other_rows,
        "m_records": integer_rows,
        "m_by_opcode": integer,
        "keccak_calls": calls,
        "keccak_lanes": 0,
        "keccak_by_flavour": keccak,
        "log_K_ram": witness.layout().log_K_ram(),
        "initial_ram_entries": witness.initial_ram().len(),
        "final_ram_words": witness.final_ram().len(),
    }))
}

impl Resources {
    pub(super) fn new(start: Instant) -> Self {
        Self {
            start,
            state: Arc::default(),
        }
    }

    pub(super) fn start_sampling(&self) -> IoResult<Sampler> {
        let resources = self.clone();
        let (stop, receiver) = channel();
        let worker = Builder::new()
            .name("continuation-rss".into())
            .spawn(move || {
                while let Err(RecvTimeoutError::Timeout) =
                    receiver.recv_timeout(Duration::from_millis(50))
                {
                    let state = resources
                        .state
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if let Some(active) = state.active.last() {
                        resources.sample(&state, active.phase, "sample", None);
                    }
                }
            })?;
        Ok(Sampler(Some((stop, worker))))
    }

    fn sample(&self, state: &State, phase: Phase, edge: &str, stage_peak: Option<usize>) {
        let elapsed_s = self.start.elapsed().as_secs_f64();
        let live = CountingAllocator::live_bytes();
        let peak = CountingAllocator::peak_bytes();
        let tracked: u64 = state.owners.values().sum();
        let _ = emit(json!({
            "kind": "resources",
            "elapsed_s": elapsed_s,
            "cut": phase.cut,
            "phase": phase.name,
            "edge": edge,
            "rss_bytes": current_rss(),
            "peak_rss_bytes": peak_rss().ok(),
            "live_requested_bytes": live,
            "peak_requested_bytes": peak,
            "stage_peak_requested_bytes": stage_peak,
            "owner_capacity_bytes": state.owners,
            "unattributed_live_requested_bytes": (live as u64).saturating_sub(tracked),
        }));
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Resources {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if attrs.metadata().fields().field("chunk").is_some() {
            let mut fields = Fields::default();
            attrs.record(&mut fields);
            if let (Some(cut), Some(span)) = (fields.chunk, ctx.span(id)) {
                let _ = span.extensions_mut().replace(Cut(cut));
            }
        }
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else { return };
        let name = span.name();
        if !measured(name) {
            return;
        }
        let Some(Cut(cut)) = span
            .scope()
            .find_map(|parent| parent.extensions().get::<Cut>().copied())
        else {
            return;
        };
        drop(span);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let phase = Phase { cut, name };
        let slot = state.slots.trailing_ones() as usize;
        let slot = (slot < u128::BITS as usize).then(|| {
            state.slots |= 1 << slot;
            let _ = CountingAllocator::stage_enter(slot);
            slot
        });
        state.active.push(Active {
            span: id.clone(),
            thread: thread::current().id(),
            phase,
            slot,
        });
        self.sample(&state, phase, "enter", None);
    }

    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        if !ctx.span(id).is_some_and(|span| measured(span.name())) {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let thread = thread::current().id();
        let Some(index) = state
            .active
            .iter()
            .rposition(|active| &active.span == id && active.thread == thread)
        else {
            return;
        };
        let active = state.active.remove(index);
        let peak = active.slot.map(|slot| {
            let peak = CountingAllocator::stage_exit(slot);
            state.slots &= !(1 << slot);
            peak
        });
        self.sample(&state, active.phase, "exit", peak);
    }

    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        let metadata = event.metadata();
        let owner_update = metadata.target() == "continuation.resources";
        let inventory = metadata.fields().field("retained_bytes").is_some()
            || metadata.fields().field("weight_bytes").is_some();
        if !owner_update && !inventory {
            return;
        }
        let mut fields = Fields::default();
        event.record(&mut fields);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let thread = thread::current().id();
        let parent_phase = state
            .active
            .iter()
            .rfind(|active| active.thread == thread)
            .map(|active| active.phase);
        if !owner_update {
            if let Some(phase) = parent_phase {
                let _ = emit(json!({
                    "kind": "resource_inventory",
                    "elapsed_s": self.start.elapsed().as_secs_f64(),
                    "cut": phase.cut,
                    "phase": phase.name,
                    "owner": fields.owner.unwrap_or_else(|| "integer bridge".into()),
                    "payload_bytes": fields.inventory,
                }));
            }
            return;
        }
        let (Some(owner), Some(bytes)) = (fields.owner, fields.bytes) else {
            return;
        };
        let _ = state.owners.insert(owner, bytes);
        let phase = match (fields.chunk, parent_phase) {
            (Some(cut), Some(phase)) if cut == phase.cut => phase,
            (Some(cut), _) => Phase {
                cut,
                name: "continuation.resources",
            },
            (None, Some(phase)) => phase,
            (None, None) => return,
        };
        self.sample(&state, phase, "owner", None);
    }
}

fn measured(name: &str) -> bool {
    ["continuation.", "rv64i.", "bitz.", "mext.", "whir."]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

#[cfg(target_os = "macos")]
pub(crate) fn current_rss() -> Option<u64> {
    use libc::{getpid, proc_pidinfo, proc_taskinfo, PROC_PIDTASKINFO};
    use std::mem::{size_of, MaybeUninit};

    let mut info = MaybeUninit::<proc_taskinfo>::uninit();
    let size = i32::try_from(size_of::<proc_taskinfo>()).ok()?;
    // SAFETY: The buffer has the exact size and alignment for PROC_PIDTASKINFO.
    let copied = unsafe {
        proc_pidinfo(
            getpid(),
            PROC_PIDTASKINFO,
            0,
            info.as_mut_ptr().cast(),
            size,
        )
    };
    if copied != size {
        return None;
    }
    // SAFETY: proc_pidinfo reported that it filled the entire buffer.
    Some(unsafe { info.assume_init() }.pti_resident_size)
}

#[cfg(target_os = "linux")]
pub(crate) fn current_rss() -> Option<u64> {
    use std::fs;

    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))?
        .trim()
        .strip_suffix("kB")?
        .trim()
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(crate) fn current_rss() -> Option<u64> {
    None
}
