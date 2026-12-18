//! Requested-heap inventories for the continuation benchmark.

use crate::continuation_cpu::{allocator::CountingAllocator, peak_rss};
use crate::continuation_stream::resources::current_rss;
use serde_json::{json, Value};
use std::{
    alloc::{GlobalAlloc, Layout},
    cell::Cell,
    collections::{hash_map::Entry, BTreeMap, HashMap},
    fmt::Debug,
    fs::File,
    io::{BufWriter, Error as IoError, Result as IoResult, Write},
    num::NonZeroUsize,
    path::Path,
    sync::{Mutex, MutexGuard, PoisonError},
    thread::{self, ThreadId},
    time::Instant,
};
use tracing::{
    field::{Field, Visit},
    span::{Attributes, Id},
    Subscriber,
};
use tracing_subscriber::{
    layer::{Context, Layer},
    registry::LookupSpan,
};

pub(crate) struct TrackingAllocator;

thread_local! {
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

struct RecursionGuard;

impl RecursionGuard {
    fn enter() -> Option<Self> {
        INSIDE
            .try_with(|inside| (!inside.replace(true)).then(|| Self))
            .ok()
            .flatten()
    }
}

impl Drop for RecursionGuard {
    fn drop(&mut self) {
        let _ = INSIDE.try_with(|inside| inside.set(false));
    }
}

// Allocation events and delegated allocator calls share the lock. A pointer
// cannot be recycled on another thread before its previous allocation ends.
static HEAP: Mutex<Option<Heap>> = Mutex::new(None);

fn heap() -> MutexGuard<'static, Option<Heap>> {
    HEAP.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: All allocation calls, including recursive bookkeeping, delegate to
// the original allocator with the original pointer and layout.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller supplies the original GlobalAlloc contract.
        unsafe { Self::allocate(layout, false) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller supplies the original GlobalAlloc contract.
        unsafe { Self::allocate(layout, true) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let guard = RecursionGuard::enter();
        if guard.is_some() {
            let mut heap = heap();
            if let Some(heap) = heap.as_mut() {
                let _ = heap.remove(pointer as usize);
            }
            // SAFETY: pointer and layout are the caller's original allocation.
            unsafe { CountingAllocator.dealloc(pointer, layout) };
        } else {
            // SAFETY: Recursive allocations use the same underlying allocator.
            unsafe { CountingAllocator.dealloc(pointer, layout) };
        }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let Some(_guard) = RecursionGuard::enter() else {
            // SAFETY: Recursive allocations use the same underlying allocator.
            return unsafe { CountingAllocator.realloc(pointer, layout, size) };
        };
        let mut heap = heap();
        // SAFETY: The caller supplies the live pointer, original layout and valid size.
        let next = unsafe { CountingAllocator.realloc(pointer, layout, size) };
        if !next.is_null() {
            let heap = heap.get_or_insert_with(Heap::new);
            if heap.remove(pointer as usize) {
                // SAFETY: CountingAllocator returned a live payload with the new size and original alignment.
                unsafe { heap.add(next, size, layout.align()) };
            }
        }
        next
    }
}

impl TrackingAllocator {
    unsafe fn allocate(layout: Layout, zeroed: bool) -> *mut u8 {
        let allocate = || {
            // SAFETY: The caller supplies a valid layout for the selected operation.
            unsafe {
                if zeroed {
                    CountingAllocator.alloc_zeroed(layout)
                } else {
                    CountingAllocator.alloc(layout)
                }
            }
        };
        let Some(_guard) = RecursionGuard::enter() else {
            return allocate();
        };
        let mut heap = heap();
        let pointer = allocate();
        if !pointer.is_null() {
            let heap = heap.get_or_insert_with(Heap::new);
            // SAFETY: CountingAllocator returned a live payload with this layout.
            unsafe { heap.add(pointer, layout.size(), layout.align()) };
        }
        pointer
    }
}

const STACK_DEPTH: usize = 12;
type Stack = [usize; STACK_DEPTH];

#[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
fn capture_stack() -> Stack {
    use libc::{backtrace, c_void};

    let mut frames = [std::ptr::null_mut::<c_void>(); STACK_DEPTH];
    // SAFETY: The array holds STACK_DEPTH pointers and remains writable for the call.
    let _ = unsafe { backtrace(frames.as_mut_ptr(), STACK_DEPTH as i32) };
    frames.map(|address| address as usize)
}

#[cfg(not(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
fn capture_stack() -> Stack {
    [0; STACK_DEPTH]
}

#[cfg(unix)]
fn image_base() -> Option<usize> {
    use libc::{dladdr, Dl_info};
    use std::mem::MaybeUninit;

    let mut info = MaybeUninit::<Dl_info>::uninit();
    // SAFETY: dladdr reads the address and writes the supplied Dl_info on success.
    if unsafe { dladdr((capture_stack as *const ()).cast(), info.as_mut_ptr()) } == 0 {
        return None;
    }
    // SAFETY: dladdr succeeded and filled the supplied Dl_info.
    Some(unsafe { info.assume_init() }.dli_fbase as usize)
}

#[cfg(not(unix))]
fn image_base() -> Option<usize> {
    None
}

#[derive(Clone, Copy)]
struct SystemAllocation {
    tagged_bytes: usize,
    usable_bytes: NonZeroUsize,
}

#[cfg(target_os = "macos")]
mod darwin {
    use super::SystemAllocation;
    use crate::continuation_cpu::allocator::tagged_layout;
    use libc::{c_uint, c_void};
    use serde_json::{json, Value};
    use std::alloc::Layout;
    use std::num::NonZeroUsize;

    #[repr(C)]
    #[derive(Default)]
    struct Statistics {
        blocks_in_use: c_uint,
        size_in_use: usize,
        max_size_in_use: usize,
        size_allocated: usize,
    }

    unsafe extern "C" {
        fn malloc_size(pointer: *const c_void) -> usize;
        fn malloc_zone_statistics(zone: *mut c_void, stats: *mut Statistics);
    }

    pub(super) unsafe fn allocation(
        pointer: *mut u8,
        bytes: usize,
        align: usize,
    ) -> Option<SystemAllocation> {
        let (tagged, offset) = tagged_layout(Layout::from_size_align(bytes, align).ok()?)?;
        // SAFETY: CountingAllocator returned this live payload pointer at `offset` from System's base.
        let usable_bytes = NonZeroUsize::new(unsafe { malloc_size(pointer.sub(offset).cast()) })?;
        Some(SystemAllocation {
            tagged_bytes: tagged.size(),
            usable_bytes,
        })
    }

    pub(super) fn statistics() -> Value {
        let mut stats = Statistics::default();
        // SAFETY: A null zone requests all zones. The ABI matches malloc/malloc.h.
        unsafe { malloc_zone_statistics(std::ptr::null_mut(), &raw mut stats) };
        json!({
            "blocks_in_use": stats.blocks_in_use,
            "bytes_in_use": stats.size_in_use,
            "touched_high_water_bytes": stats.max_size_in_use,
            "reserved_bytes": stats.size_allocated,
        })
    }
}

#[cfg(not(target_os = "macos"))]
mod darwin {
    use super::SystemAllocation;
    use serde_json::Value;

    pub(super) unsafe fn allocation(_: *mut u8, _: usize, _: usize) -> Option<SystemAllocation> {
        None
    }

    pub(super) fn statistics() -> Value {
        Value::Null
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct Phase {
    cut: Option<usize>,
    name: &'static str,
    owner: &'static str,
    file: Option<&'static str>,
    line: Option<u32>,
}

impl Phase {
    const UNSCOPED: Self = Self {
        cut: None,
        name: "unscoped",
        owner: "unscoped",
        file: None,
        line: None,
    };
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum Scope {
    Thread,
    ActiveCut,
    Unscoped,
}

impl Scope {
    fn name(self) -> &'static str {
        match self {
            Self::Thread => "thread",
            Self::ActiveCut => "active_cut",
            Self::Unscoped => "unscoped",
        }
    }
}

#[derive(Clone, Copy)]
struct Allocation {
    serial: u64,
    bytes: usize,
    align: usize,
    system: Option<SystemAllocation>,
    phase: Phase,
    scope: Scope,
    stack: usize,
}

#[derive(Default)]
struct Total {
    bytes: usize,
    allocations: usize,
}

struct Peak {
    bytes: usize,
    serial: u64,
    phase: Phase,
    elapsed_us: u64,
    counted_bytes: usize,
    ended: Vec<(usize, Allocation)>,
}

impl Peak {
    fn new(bytes: usize, serial: u64, phase: Phase, elapsed_us: u64) -> Self {
        Self {
            bytes,
            serial,
            phase,
            elapsed_us,
            counted_bytes: CountingAllocator::live_bytes(),
            ended: Vec::new(),
        }
    }

    fn record_end(&mut self, address: usize, allocation: Allocation) {
        if allocation.serial <= self.serial {
            self.ended.push((address, allocation));
        }
    }

    fn update(&mut self, bytes: usize, serial: u64, phase: Phase, elapsed_us: u64) {
        if bytes > self.bytes {
            self.bytes = bytes;
            self.serial = serial;
            self.phase = phase;
            self.elapsed_us = elapsed_us;
            self.counted_bytes = CountingAllocator::live_bytes();
            self.ended.clear();
        }
    }
}

struct Active {
    span: Id,
    thread: ThreadId,
    phase: Phase,
}

struct Heap {
    start: Instant,
    bytes: usize,
    serial: u64,
    active: Vec<Active>,
    live: HashMap<usize, Allocation>,
    stacks: Vec<Stack>,
    stack_ids: HashMap<Stack, usize>,
    totals: HashMap<(Phase, Scope), Total>,
    process: Peak,
    cut: Option<(usize, Peak)>,
    report: Option<Report>,
}

impl Heap {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            bytes: 0,
            serial: 0,
            active: Vec::new(),
            live: HashMap::new(),
            stacks: Vec::new(),
            stack_ids: HashMap::new(),
            totals: HashMap::new(),
            process: Peak::new(0, 0, Phase::UNSCOPED, 0),
            cut: None,
            report: None,
        }
    }

    fn elapsed_us(&self) -> u64 {
        self.start.elapsed().as_micros() as u64
    }

    fn origin(&self) -> (Phase, Scope) {
        let thread = thread::current().id();
        if let Some(active) = self
            .active
            .iter()
            .rev()
            .find(|active| active.thread == thread)
        {
            (active.phase, Scope::Thread)
        } else if let Some(active) = self.active.last() {
            (active.phase, Scope::ActiveCut)
        } else {
            (Phase::UNSCOPED, Scope::Unscoped)
        }
    }

    unsafe fn add(&mut self, pointer: *mut u8, bytes: usize, align: usize) {
        let (phase, scope) = self.origin();
        let stack = capture_stack();
        let stack = *self.stack_ids.entry(stack).or_insert_with(|| {
            let index = self.stacks.len();
            self.stacks.push(stack);
            index
        });
        self.serial += 1;
        let _ = self.live.insert(
            pointer as usize,
            Allocation {
                serial: self.serial,
                bytes,
                align,
                // SAFETY: The caller guarantees a live payload from CountingAllocator with this layout.
                system: unsafe { darwin::allocation(pointer, bytes, align) },
                phase,
                scope,
                stack,
            },
        );
        self.bytes += bytes;
        let total = self.totals.entry((phase, scope)).or_default();
        total.bytes += bytes;
        total.allocations += 1;
        if self.bytes > self.process.bytes
            || self
                .cut
                .as_ref()
                .is_some_and(|(_, peak)| self.bytes > peak.bytes)
        {
            let elapsed_us = self.elapsed_us();
            self.process
                .update(self.bytes, self.serial, phase, elapsed_us);
            if let Some((_, peak)) = &mut self.cut {
                peak.update(self.bytes, self.serial, phase, elapsed_us);
            }
        }
    }

    fn remove(&mut self, address: usize) -> bool {
        let Some(allocation) = self.live.remove(&address) else {
            return false;
        };
        self.bytes -= allocation.bytes;
        if let Entry::Occupied(mut total) = self.totals.entry((allocation.phase, allocation.scope))
        {
            let group = total.get_mut();
            group.bytes -= allocation.bytes;
            group.allocations -= 1;
            if group.allocations == 0 {
                let _ = total.remove();
            }
        }
        self.process.record_end(address, allocation);
        if let Some((_, peak)) = &mut self.cut {
            peak.record_end(address, allocation);
        }
        true
    }

    fn sample(&mut self, phase: Phase, edge: &str) {
        let elapsed_us = self.elapsed_us();
        let counted_bytes = CountingAllocator::live_bytes();
        let Some(report) = &mut self.report else {
            return;
        };
        if !report.wants(phase.cut) {
            return;
        }
        let rss_bytes = current_rss();
        let malloc_zones = darwin::statistics();
        let totals = self.totals.iter().collect::<BTreeMap<_, _>>();
        let groups = totals
            .into_iter()
            .map(|((origin, scope), total)| group(*origin, *scope, total))
            .collect::<Vec<_>>();
        report.write(&json!({
            "kind": "heap_live",
            "cut": phase.cut,
            "phase": phase.name,
            "edge": edge,
            "elapsed_us": elapsed_us,
            "requested_bytes": self.bytes,
            "counted_bytes": counted_bytes,
            "bookkeeping_bytes": counted_bytes.saturating_sub(self.bytes),
            "rss_bytes": rss_bytes,
            "rss_high_water_bytes": peak_rss().ok(),
            "malloc_zones": malloc_zones,
            "groups": groups,
        }));
    }

    fn emit_peak(&mut self, measured_cut: Option<usize>, peak: &Peak) {
        let Some(report) = &mut self.report else {
            return;
        };
        let mut groups = BTreeMap::<_, Total>::new();
        let allocations = self
            .live
            .iter()
            .filter(|(_, allocation)| allocation.serial <= peak.serial)
            .map(|(&address, &allocation)| (address, allocation))
            .chain(peak.ended.iter().copied());
        let count = allocations.clone().count();
        let total_bytes: usize = allocations
            .clone()
            .map(|(_, allocation)| allocation.bytes)
            .sum();
        let system_totals =
            allocations
                .clone()
                .try_fold((0usize, 0usize), |(tagged, usable), (_, allocation)| {
                    let system = allocation.system?;
                    Some((
                        tagged + system.tagged_bytes,
                        usable + system.usable_bytes.get(),
                    ))
                });
        report.write(&json!({
            "kind": "heap_peak",
            "measured_cut": measured_cut,
            "cut": peak.phase.cut,
            "phase": peak.phase.name,
            "elapsed_us": peak.elapsed_us,
            "requested_bytes": peak.bytes,
            "counted_bytes": peak.counted_bytes,
            "bookkeeping_bytes": peak.counted_bytes.saturating_sub(peak.bytes),
            "inventory_bytes": total_bytes,
            "inventory_tagged_bytes": system_totals.map(|(tagged, _)| tagged),
            "inventory_usable_bytes": system_totals.map(|(_, usable)| usable),
            "allocation_tag_bytes": system_totals.and_then(|(tagged, _)| tagged.checked_sub(total_bytes)),
            "allocation_rounding_bytes": system_totals.and_then(|(tagged, usable)| usable.checked_sub(tagged)),
            "allocations": count,
        }));
        for (address, allocation) in allocations {
            let total = groups
                .entry((allocation.phase, allocation.scope))
                .or_default();
            total.bytes += allocation.bytes;
            total.allocations += 1;
            report.write(&json!({
                "kind": "heap_peak_allocation",
                "measured_cut": measured_cut,
                "address": address,
                "serial": allocation.serial,
                "bytes": allocation.bytes,
                "align": allocation.align,
                "tagged_bytes": allocation.system.map(|system| system.tagged_bytes),
                "usable_bytes": allocation.system.map(|system| system.usable_bytes.get()),
                "owner": allocation.phase.owner,
                "phase": allocation.phase.name,
                "allocated_cut": allocation.phase.cut,
                "scope": allocation.scope.name(),
                "file": allocation.phase.file,
                "line": allocation.phase.line,
                "stack": self.stacks.get(allocation.stack),
            }));
        }
        let groups = groups
            .into_iter()
            .map(|((phase, scope), total)| group(phase, scope, &total))
            .collect::<Vec<_>>();
        report.write(&json!({
            "kind": "heap_peak_groups",
            "measured_cut": measured_cut,
            "groups": groups,
        }));
    }

    fn begin_cut(&mut self, phase: Phase) {
        let Some(index) = phase.cut else { return };
        if self.cut.as_ref().is_some_and(|(cut, _)| *cut == index) {
            return;
        }
        self.end_cut();
        if self
            .report
            .as_ref()
            .is_some_and(|report| report.wants(Some(index)))
        {
            self.cut = Some((
                index,
                Peak::new(self.bytes, self.serial, phase, self.elapsed_us()),
            ));
        }
    }

    fn end_cut(&mut self) {
        if let Some((index, peak)) = self.cut.take() {
            self.emit_peak(Some(index), &peak);
        }
    }
}

fn group(phase: Phase, scope: Scope, total: &Total) -> Value {
    json!({
        "owner": phase.owner,
        "phase": phase.name,
        "allocated_cut": phase.cut,
        "scope": scope.name(),
        "bytes": total.bytes,
        "allocations": total.allocations,
    })
}

struct Report {
    writer: BufWriter<File>,
    error: Option<IoError>,
    selected_cuts: Option<Vec<usize>>,
}

impl Report {
    fn write(&mut self, value: &Value) {
        if self.error.is_none() {
            self.error = serde_json::to_writer(&mut self.writer, value)
                .map_err(IoError::other)
                .and_then(|()| self.writer.write_all(b"\n"))
                .err();
        }
    }

    fn wants(&self, cut: Option<usize>) -> bool {
        self.selected_cuts
            .as_ref()
            .zip(cut)
            .is_none_or(|(indices, index)| indices.contains(&index))
    }
}

#[derive(Default)]
struct Chunk(Option<usize>);

impl Visit for Chunk {
    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "chunk" {
            self.0 = usize::try_from(value).ok();
        }
    }

    fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}
}

pub(crate) struct HeapSpans;

impl HeapSpans {
    pub(crate) fn new(path: &Path, selected_cuts: Option<&[usize]>) -> IoResult<Self> {
        let _guard = RecursionGuard::enter();
        let mut heap = heap();
        let heap = heap.get_or_insert_with(Heap::new);
        let mut report = Report {
            writer: BufWriter::new(File::create(path)?),
            error: None,
            selected_cuts: selected_cuts.map(<[usize]>::to_vec),
        };
        report.write(&json!({
            "kind": "heap_start",
            "allocator": "Rust System through CountingAllocator",
            "image_base": image_base(),
            "malloc_aggressive_madvise": std::env::var("MallocAggressiveMadvise").ok(),
            "malloc_large_cache": std::env::var("MallocLargeCache").ok(),
            "malloc_nano_zone": std::env::var("MallocNanoZone").ok(),
            "malloc_conf": std::env::var("MALLOC_CONF").ok(),
        }));
        heap.report = Some(report);
        Ok(Self)
    }

    pub(crate) fn finish() -> IoResult<()> {
        let _guard = RecursionGuard::enter();
        let mut heap = heap();
        let Some(heap) = heap.as_mut() else {
            return Ok(());
        };
        if heap.report.is_none() {
            return Ok(());
        }
        heap.end_cut();
        let phase = Phase::UNSCOPED;
        let final_peak = Peak::new(heap.bytes, heap.serial, phase, heap.elapsed_us());
        let process = std::mem::replace(&mut heap.process, final_peak);
        heap.emit_peak(None, &process);
        let Some(mut report) = heap.report.take() else {
            return Ok(());
        };
        report.write(&json!({
            "kind": "heap_finish",
            "elapsed_us": heap.elapsed_us(),
            "requested_bytes": heap.bytes,
            "counted_bytes": CountingAllocator::live_bytes(),
            "rss_high_water_bytes": peak_rss().ok(),
        }));
        match report.error {
            Some(error) => Err(error),
            None => report.writer.flush(),
        }
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for HeapSpans {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if attrs.metadata().fields().field("chunk").is_some() {
            let mut chunk = Chunk::default();
            attrs.record(&mut chunk);
            if let Some(span) = ctx.span(id) {
                let _ = span.extensions_mut().replace(chunk);
            }
        }
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else { return };
        let metadata = span.metadata();
        let cut = span
            .scope()
            .find_map(|parent| parent.extensions().get::<Chunk>().and_then(|chunk| chunk.0));
        let name = metadata.name();
        if cut.is_none() && classify(name, None).is_none() {
            return;
        }
        let Some(_guard) = RecursionGuard::enter() else {
            return;
        };
        let mut heap = heap();
        let Some(heap) = heap.as_mut() else { return };
        let thread = thread::current().id();
        let inherited = heap
            .active
            .iter()
            .rev()
            .find(|active| active.thread == thread)
            .or_else(|| heap.active.last());
        let owner =
            classify(name, inherited.map(|active| active.phase.owner)).unwrap_or("continuation");
        let phase = Phase {
            cut: cut.or(inherited.and_then(|active| active.phase.cut)),
            name,
            owner,
            file: metadata.file(),
            line: metadata.line(),
        };
        // Cut `i`'s window is its proof, which also covers the producer
        // preparing cut `i + 1`; only cut 0's window opens at preparation.
        if name == "continuation.consume"
            || (name == "continuation.prepare" && phase.cut == Some(0))
        {
            heap.begin_cut(phase);
        }
        heap.active.push(Active {
            span: id.clone(),
            thread,
            phase,
        });
        heap.sample(phase, "enter");
    }

    fn on_exit(&self, id: &Id, _: Context<'_, S>) {
        let Some(_guard) = RecursionGuard::enter() else {
            return;
        };
        let mut heap = heap();
        let Some(heap) = heap.as_mut() else { return };
        let thread = thread::current().id();
        let Some(index) = heap
            .active
            .iter()
            .rposition(|active| active.thread == thread && active.span == *id)
        else {
            return;
        };
        let active = heap.active.remove(index);
        heap.sample(active.phase, "exit");
        if active.phase.name == "continuation.consume" {
            heap.end_cut();
        }
    }
}

fn classify(name: &str, inherited: Option<&'static str>) -> Option<&'static str> {
    let owners = [
        ("continuation.snapshot.sparse_image", "ram_image"),
        ("continuation.snapshot", "snapshot"),
        ("continuation.certificate", "snapshot_certificate"),
        ("continuation.static_setup", "statics"),
        ("continuation.witness", "witness"),
        ("continuation.prepare", "trace"),
        ("continuation.chunk", "witness"),
        ("mext.witness.committed_rows", "family_rows"),
        ("bitz.auxiliary", "integer_auxiliary"),
        ("bitz.exponent", "integer_exponent"),
        ("bitz.product_tree", "integer_exponent"),
        ("bitz.", "integer"),
        ("rv64i.memory.", "ram"),
        ("rv64i.router.", "router"),
        ("rv64i.spartan.", "spartan"),
        ("rv64i.relayout", "witness"),
        ("rv64i.reduce.", "cycle_reduction"),
        ("rv64i.commit", "trace_commitment"),
        ("rv64i.open", "trace_opening"),
    ];
    if name.contains("keccak") {
        Some("keccak")
    } else if let Some((_, owner)) = owners.iter().find(|(prefix, _)| name.starts_with(prefix)) {
        Some(owner)
    } else if name.starts_with("whir.") || name.starts_with("pcs.") {
        inherited.or(Some("pcs"))
    } else if name.starts_with("mext.") {
        inherited
            .filter(|&owner| owner == "keccak")
            .or(Some("family"))
    } else if name.starts_with("rv64i.") {
        inherited.or(Some("rv64i"))
    } else {
        inherited
    }
}
