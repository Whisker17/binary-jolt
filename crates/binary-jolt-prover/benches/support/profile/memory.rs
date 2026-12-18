use super::{chrome_trace::cpu_time, real_profile::allocator::CountingAllocator};
use libc::CLOCK_PROCESS_CPUTIME_ID;
use serde_json::Value;
use std::{
    cmp::Reverse,
    collections::HashMap,
    error::Error,
    fs::File,
    io::{BufWriter, Write},
    sync::{Arc, Mutex, PoisonError},
    thread::ThreadId,
};
use tracing::{span::Id, Subscriber};
use tracing_subscriber::{
    layer::{Context, Layer},
    registry::LookupSpan,
};
type BenchError = Box<dyn Error + Send + Sync>;
#[derive(Clone, Default)]
pub(super) struct ProfileMemory(Arc<Mutex<TraceState>>);

struct TraceState {
    memory: Vec<Value>,
    active: HashMap<ThreadId, Vec<ActiveSpan>>,
    slots: [bool; 128],
    omitted_intervals: usize,
    primary_thread: Option<ThreadId>,
}

impl Default for TraceState {
    fn default() -> Self {
        CountingAllocator::begin(128 * 1024);
        Self {
            memory: Vec::new(),
            active: HashMap::new(),
            slots: [false; 128],
            omitted_intervals: 0,
            primary_thread: None,
        }
    }
}

struct ActiveSpan {
    id: u64,
    sequence: usize,
    slot: usize,
    entry: usize,
    name: &'static str,
    process_cpu_ns: Option<u64>,
}

impl ProfileMemory {
    pub(super) fn write_sidecar(&self, path: &str) {
        CountingAllocator::stop();
        let state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut allocations: Vec<_> = CountingAllocator::entries().collect();
        allocations.sort_unstable_by_key(|&(bytes, _)| Reverse(bytes));
        allocations.truncate(10);
        let memory = serde_json::json!({
            "schema": "span_memory_v1",
            "scope": "process_live_requested_bytes_including_concurrent_work",
            "intervals": state.memory,
            "omitted_intervals": state.omitted_intervals,
            "largest_allocations": allocations.iter().map(|&(bytes, sequence)| serde_json::json!({
                "bytes": bytes, "span_sequence": sequence,
                "element_type": null, "length": null,
                "attribution": "primary_active_span_during_allocation_not_type_or_buffer_owner"
            })).collect::<Vec<_>>(),
            "allocation_inventory_overflow": CountingAllocator::overflow(),
        });
        if let Err(error) = File::create(format!("{path}.memory.json"))
            .map_err(BenchError::from)
            .and_then(|file| {
                serde_json::to_writer(BufWriter::new(file), &memory).map_err(BenchError::from)
            })
        {
            let _ = writeln!(std::io::stderr().lock(), "Memory trace sidecar: {error}");
        }
    }
}
impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for ProfileMemory {
    fn on_enter(&self, id: &Id, context: Context<'_, S>) {
        let Some(span) = context.span(id) else { return };
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(slot) = state.slots.iter().position(|used| !used) else {
            state.omitted_intervals += 1;
            return;
        };
        state.slots[slot] = true;
        let entry = CountingAllocator::stage_enter(slot);
        let sequence = state.memory.len() + state.active.values().map(Vec::len).sum::<usize>();
        let thread = std::thread::current().id();
        let primary = *state.primary_thread.get_or_insert(thread) == thread;
        if primary {
            CountingAllocator::phase(sequence);
        }
        state
            .active
            .entry(std::thread::current().id())
            .or_default()
            .push(ActiveSpan {
                id: id.into_u64(),
                sequence,
                slot,
                entry,
                name: span.name(),
                process_cpu_ns: cpu_time(CLOCK_PROCESS_CPUTIME_ID),
            });
    }
    fn on_exit(&self, id: &Id, _context: Context<'_, S>) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let thread = std::thread::current().id();
        let primary = state.primary_thread == Some(thread);
        let Some(stack) = state.active.get_mut(&thread) else {
            return;
        };
        let Some(index) = stack.iter().rposition(|span| span.id == id.into_u64()) else {
            return;
        };
        let active = stack.remove(index);
        if primary {
            CountingAllocator::phase(stack.last().map_or(usize::MAX, |span| span.sequence));
        }
        let peak = CountingAllocator::stage_exit(active.slot);
        let process_cpu_end_ns = cpu_time(CLOCK_PROCESS_CPUTIME_ID);
        // stage_exit drains allocator updates before this slot can be reused.
        state.slots[active.slot] = false;
        state.memory.push(serde_json::json!({
            "sequence": active.sequence,
            "thread": std::thread::current().name().unwrap_or("unnamed"),
            "thread_id": format!("{thread:?}"),
            "primary": primary,
            "name": active.name,
            "entry_bytes": active.entry,
            "exit_bytes": CountingAllocator::live_bytes(),
            "peak_bytes": peak,
            "process_cpu_start_ns": active.process_cpu_ns,
            "process_cpu_end_ns": process_cpu_end_ns,
            "process_cpu_ns": active.process_cpu_ns.and_then(|start| {
                process_cpu_end_ns.map(|end| end.saturating_sub(start))
            }),
        }));
    }
}
