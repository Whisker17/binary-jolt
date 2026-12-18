use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Debug;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use binary_jolt_cuda::device::telemetry::{monotonic_ns, thread_clock_id};
use binary_jolt_cuda::DeviceTelemetry;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::prover::{prove_admitted_in, ProvingBackend};
use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
use binary_jolt_verifier::proof::inspect_checked;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::join_schedule::Selection;
use binary_jolt_verifier::whir::params::ParameterSet;
use libc::{getrusage, rusage, timeval, RUSAGE_SELF};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Subscriber};
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::Layer;

use super::fixture::Fixture;
use super::{debug, Failure};

/// The share of its parent that makes a lone child span a wrapper.
const WRAPPER_SHARE: f64 = 0.95;
/// The name of the span around each timed proof.
pub(super) const ROOT: &str = "audit.prove";
const ROUTER_TIMING_TARGET: &str = "binary_jolt_cuda::router_cycles_timing";
const ROUTER_PLAN_TARGET: &str = "binary_jolt_cuda::router_cycles_plan";

pub(super) fn ms(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * 1e3
}

pub(super) fn process_usage() -> Option<rusage> {
    // SAFETY: a zeroed rusage is valid and getrusage writes only to this local.
    unsafe {
        let mut usage = std::mem::zeroed::<rusage>();
        (getrusage(RUSAGE_SELF, &raw mut usage) == 0).then_some(usage)
    }
}

/// Process totals include the Rayon workers that fill the bridge tables.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct BridgeUsage {
    pub(super) minor_faults: i64,
    pub(super) user_ms: f64,
    pub(super) system_ms: f64,
}

impl BridgeUsage {
    fn sample() -> Option<Self> {
        let usage = process_usage()?;
        let millis = |time: timeval| time.tv_sec as f64 * 1e3 + time.tv_usec as f64 / 1e3;
        Some(Self {
            minor_faults: usage.ru_minflt,
            user_ms: millis(usage.ru_utime),
            system_ms: millis(usage.ru_stime),
        })
    }

    fn elapsed(self) -> Option<Self> {
        let end = Self::sample()?;
        Some(Self {
            minor_faults: end.minor_faults - self.minor_faults,
            user_ms: end.user_ms - self.user_ms,
            system_ms: end.system_ms - self.system_ms,
        })
    }
}

/// One proof's span, timed from its first entry to its last exit.
#[derive(Clone, Copy, Debug)]
pub(super) struct SpanRecord {
    pub(super) seq: u64,
    pub(super) parent: Option<u64>,
    pub(super) name: &'static str,
    pub(super) ms: f64,
    pub(super) start_ns: u64,
    pub(super) end_ns: u64,
    pub(super) thread_id: u64,
    pub(super) telemetry: DeviceTelemetry,
    pub(super) exclusive: DeviceTelemetry,
    pub(super) waits: u64,
    pub(super) bridge: Option<BridgeUsage>,
}

/// A span's sequence number, parent and first and last entry.
struct Timing {
    seq: u64,
    parent: Option<u64>,
    first: Option<Instant>,
    last: Option<Instant>,
    first_ns: Option<u64>,
    last_ns: Option<u64>,
    thread_id: u64,
    telemetry: DeviceTelemetry,
    exclusive: DeviceTelemetry,
    waits: u64,
    device_ms: Option<f64>,
    bridge: Option<Box<BridgeSamples>>,
}

// Only the three bridge spans need process samples.
struct BridgeSamples {
    start: BridgeUsage,
    elapsed: Option<BridgeUsage>,
}

struct Entry {
    start: DeviceTelemetry,
    waits: u64,
    children: DeviceTelemetry,
    child_waits: u64,
}

thread_local! {
    static STACK: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
struct DeviceTiming(Option<f64>);

impl Visit for DeviceTiming {
    fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}

    fn record_f64(&mut self, field: &Field, value: f64) {
        if field.name() == "device_ms" {
            self.0 = Some(value);
        }
    }
}

#[derive(Default)]
pub(super) struct RouterTiming {
    pub(super) phase: String,
    pub(super) index: u64,
    pub(super) start_ns: Option<u64>,
    pub(super) end_ns: Option<u64>,
}

impl Visit for RouterTiming {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "phase" {
            self.phase = value.into();
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "index" => self.index = value,
            "start_ns" => self.start_ns = Some(value),
            "end_ns" => self.end_ns = Some(value),
            _ => {}
        }
    }

    fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}
}

pub(super) type RouterPlan = Vec<(String, u64)>;

#[derive(Default)]
struct RouterPlanEvent(RouterPlan);

impl Visit for RouterPlanEvent {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if field.name() == "steps" {
            self.parse(&format!("{value:?}"));
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "steps" {
            self.parse(value);
        }
    }
}

impl RouterPlanEvent {
    fn parse(&mut self, value: &str) {
        for item in value.trim_matches('"').split(',').filter(|s| !s.is_empty()) {
            if let Some((phase, idx)) = item.split_once(':') {
                if let Ok(index) = idx.parse::<u64>() {
                    self.0.push((phase.into(), index));
                }
            }
        }
    }
}

/// Records every closed span. Sequence numbers, unlike span IDs, are never
/// reused, so parent links stay unique across proofs.
#[derive(Clone, Default)]
pub(super) struct Recorder {
    spans: Arc<Mutex<Vec<SpanRecord>>>,
    router_timings: Arc<Mutex<Vec<RouterTiming>>>,
    router_plan: Arc<Mutex<Option<RouterPlan>>>,
    next: Arc<AtomicU64>,
    diagnostic: bool,
}

impl Recorder {
    pub(super) fn with_diagnostic(&self, diagnostic: bool) -> Self {
        Self {
            next: Arc::clone(&self.next),
            diagnostic,
            ..Self::default()
        }
    }

    // The certificate worker inherits this dispatcher when the stream creates it.
    pub(super) fn scoped<R>(&self, body: impl FnOnce(&Self) -> R) -> R {
        let recorder = self.with_diagnostic(self.diagnostic);
        let subscriber =
            tracing_subscriber::registry().with(recorder.clone().with_filter(LevelFilter::INFO));
        tracing::subscriber::with_default(subscriber, || body(&recorder))
    }

    pub(super) fn timed<T>(&self, body: impl FnOnce() -> T) -> (T, Run) {
        let wall_start = self.diagnostic.then(monotonic_ns);
        let start = Instant::now();
        let result = tracing::info_span!(target: "gpu_stage_audit", "audit.prove").in_scope(body);
        let total_ms = ms(start.elapsed());
        let wall_end = self.diagnostic.then(monotonic_ns);
        let spans = self.take();
        let root = spans
            .iter()
            .find(|span| span.name == ROOT)
            .map(|span| span.seq);
        // The main thread and the drained certificate worker have disjoint counters.
        let telemetry = spans
            .iter()
            .filter(|span| {
                span.parent.is_none()
                    && matches!(span.name, ROOT | "continuation.certificate.worker")
            })
            .fold(DeviceTelemetry::default(), |sum, span| {
                sum.plus(span.telemetry)
            });
        (
            result,
            Run {
                bytes: Vec::new(),
                total_ms,
                wall_ns: wall_start.zip(wall_end).map_or(0..0, |(s, e)| s..e),
                telemetry,
                spans,
                router_timings: self.take_router_timings(),
                router_plan: self.take_router_plan(),
                root,
                sparse_members: 0,
                hosted_integer_records: false,
                committed_join: false,
            },
        )
    }

    pub(super) fn take(&self) -> Vec<SpanRecord> {
        std::mem::take(&mut *self.spans.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(super) fn take_router_timings(&self) -> Vec<RouterTiming> {
        std::mem::take(
            &mut *self
                .router_timings
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    pub(super) fn take_router_plan(&self) -> Option<RouterPlan> {
        self.router_plan
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Recorder {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        if !self.diagnostic {
            return;
        }
        match event.metadata().target() {
            ROUTER_TIMING_TARGET => {
                let mut timing = RouterTiming::default();
                event.record(&mut timing);
                self.router_timings
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(timing);
            }
            ROUTER_PLAN_TARGET => {
                let mut plan = RouterPlanEvent::default();
                event.record(&mut plan);
                *self
                    .router_plan
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) = Some(plan.0);
            }
            _ => {}
        }
    }

    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else {
            return;
        };
        let parent = span
            .parent()
            .and_then(|parent| parent.extensions().get::<Timing>().map(|timing| timing.seq));
        let seq = self.next.fetch_add(1, Ordering::Relaxed);
        let mut device = DeviceTiming::default();
        attrs.record(&mut device);
        span.extensions_mut().insert(Timing {
            seq,
            parent,
            first: None,
            last: None,
            first_ns: None,
            last_ns: None,
            thread_id: if self.diagnostic {
                thread_clock_id()
            } else {
                0
            },
            telemetry: DeviceTelemetry::default(),
            exclusive: DeviceTelemetry::default(),
            waits: 0,
            device_ms: device.0,
            bridge: None,
        });
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        let mut device = DeviceTiming::default();
        values.record(&mut device);
        if let (Some(milliseconds), Some(span)) = (device.0, ctx.span(id)) {
            if let Some(timing) = span.extensions_mut().get_mut::<Timing>() {
                timing.device_ms = Some(milliseconds);
            }
        }
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            if let Some(timing) = span.extensions_mut().get_mut::<Timing>() {
                if timing.first.is_none()
                    && matches!(
                        span.name(),
                        "bitz.bridge.prefix_tables"
                            | "bitz.bridge.cycle_weight_storage"
                            | "bitz.bridge.cycle_record_weights"
                    )
                {
                    timing.bridge = BridgeUsage::sample().map(|start| {
                        Box::new(BridgeSamples {
                            start,
                            elapsed: None,
                        })
                    });
                }
                let _ = timing.first.get_or_insert_with(Instant::now);
                if self.diagnostic {
                    let _ = timing.first_ns.get_or_insert_with(monotonic_ns);
                }
                STACK.with_borrow_mut(|stack| {
                    stack.push(Entry {
                        start: DeviceTelemetry::local(),
                        waits: DeviceTelemetry::local_waits(),
                        children: DeviceTelemetry::default(),
                        child_waits: 0,
                    });
                });
            }
        }
    }

    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            if let Some(timing) = span.extensions_mut().get_mut::<Timing>() {
                timing.last = Some(Instant::now());
                if self.diagnostic {
                    timing.last_ns = Some(monotonic_ns());
                }
                if let Some(bridge) = &mut timing.bridge {
                    bridge.elapsed = bridge.start.elapsed();
                }
                STACK.with_borrow_mut(|stack| {
                    let Some(entry) = stack.pop() else { return };
                    let traffic = DeviceTelemetry::local().since(entry.start);
                    let waits = DeviceTelemetry::local_waits() - entry.waits;
                    if span.name() == ROOT {
                        // A nested audit has its own dispatcher but shares this thread's counters.
                        for ancestor in stack {
                            ancestor.start = ancestor.start.plus(traffic);
                            ancestor.waits += waits;
                        }
                    } else if let Some(parent) = stack.last_mut() {
                        parent.children = parent.children.plus(traffic);
                        parent.child_waits += waits;
                    }
                    timing.telemetry = timing.telemetry.plus(traffic);
                    timing.exclusive = timing.exclusive.plus(traffic.since(entry.children));
                    timing.waits += waits - entry.child_waits;
                });
            }
        }
    }

    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(&id) else {
            return;
        };
        let extensions = span.extensions();
        let Some(timing) = extensions.get::<Timing>() else {
            return;
        };
        let (Some(start), Some(stop)) = (timing.first, timing.last) else {
            return;
        };
        let record = SpanRecord {
            seq: timing.seq,
            parent: timing.parent,
            name: span.name(),
            ms: timing
                .device_ms
                .unwrap_or_else(|| ms(stop.saturating_duration_since(start))),
            start_ns: timing.first_ns.unwrap_or(0),
            end_ns: timing.last_ns.unwrap_or(0),
            thread_id: timing.thread_id,
            telemetry: timing.telemetry,
            exclusive: timing.exclusive,
            waits: timing.waits,
            bridge: timing.bridge.as_ref().and_then(|samples| samples.elapsed),
        };
        self.spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(record);
    }
}

/// One timed, verified proof.
pub(super) struct Run {
    pub(super) bytes: Vec<u8>,
    pub(super) total_ms: f64,
    pub(super) wall_ns: Range<u64>,
    pub(super) telemetry: DeviceTelemetry,
    pub(super) spans: Vec<SpanRecord>,
    pub(super) router_timings: Vec<RouterTiming>,
    pub(super) router_plan: Option<RouterPlan>,
    pub(super) root: Option<u64>,
    pub(super) hosted_integer_records: bool,
    pub(super) sparse_members: usize,
    pub(super) committed_join: bool,
}

impl Run {
    pub(super) fn validate_traffic(&self) -> Result<(), Failure> {
        let exclusive = self
            .spans
            .iter()
            .fold(DeviceTelemetry::default(), |total, span| {
                total.plus(span.exclusive)
            });
        if exclusive != self.telemetry {
            return Err(format!(
                "exclusive producer totals {exclusive:?} differ from drained proof traffic {:?}",
                self.telemetry
            )
            .into());
        }
        Ok(())
    }
}

pub(super) fn trace_uses_committed_join(
    log_rows: usize,
    statics: Option<StaticGeometry>,
) -> Result<bool, Failure> {
    let Some(statics) = statics else {
        return Ok(false);
    };
    let choice = Selection::new(BitsGeometry { log_rows }, statics, ParameterSet::default())?;
    Ok(matches!(choice, Selection::Join(_)))
}

/// Proves `fixture` through `proving` under the root span, then verifies the
/// proof outside the timing.
pub(super) fn prove_timed(
    recorder: &Recorder,
    fixture: &Fixture,
    proving: &impl ProvingBackend,
) -> Result<Run, Failure> {
    let backend = BinaryJoltBackend::optimized();
    let parameters = ParameterSet::default();
    let (proof, run) = recorder.scoped(|recorder| {
        recorder.timed(|| {
            prove_admitted_in(
                &fixture.preprocessing,
                &fixture.statement,
                &fixture.witness,
                None,
                &backend,
                proving,
                &parameters,
                SourcePreparation::Cpu,
                |_| {},
            )
        })
    });
    let proof = proof.map_err(debug)?;
    let verifier = fixture.preprocessing.verifier();
    verify(VerifyRequest::bytes(
        verifier,
        &fixture.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .map(drop)
    .map_err(|error| format!("the proof fails verification: {error:?}"))?;
    let checked = inspect_checked(&proof, verifier, &fixture.statement)?;
    let sparse_members = checked.sparse_geometry().map_or(0, |sparse| {
        // The auxiliary member shares the sparse schedule but has its own opening.
        let auxiliary = checked
            .prepared_integer()
            .ok()
            .and_then(|integer| integer.auxiliary())
            .or_else(|| checked.bigint_auxiliary());
        sparse.degrees().count() - usize::from(auxiliary.is_some())
    });
    Ok(Run {
        bytes: proof,
        hosted_integer_records: checked.families().has_integer_records(),
        sparse_members,
        committed_join: trace_uses_committed_join(
            checked.families().placement().log_rows(),
            checked.static_geometry(),
        )?,
        ..run
    })
}

/// The top-level spans of `run`: the root's children, with each lone child
/// that covers at least [`WRAPPER_SHARE`] of its parent replaced by its own
/// children.
fn top_level(run: &Run) -> HashSet<u64> {
    let Some(mut parent) = run.root else {
        return HashSet::new();
    };
    let mut parent_ms = run.total_ms;
    loop {
        let children: Vec<&SpanRecord> = (run.spans.iter())
            .filter(|span| span.parent == Some(parent))
            .collect();
        if let [only] = children[..] {
            let nested = run.spans.iter().any(|span| span.parent == Some(only.seq));
            if nested && only.ms >= WRAPPER_SHARE * parent_ms {
                (parent, parent_ms) = (only.seq, only.ms);
                continue;
            }
        }
        return children.iter().map(|span| span.seq).collect();
    }
}

/// A span name's summed time and telemetry over one proof.
#[derive(Clone, Copy, Default)]
pub(super) struct Stat {
    pub(super) ms: f64,
    pub(super) telemetry: DeviceTelemetry,
    pub(super) count: u64,
    pub(super) exclusive: DeviceTelemetry,
    pub(super) waits: u64,
    pub(super) bridge: Option<BridgeUsage>,
}

/// Each `(span name, top-level)` pair's [`Stat`] and the unaccounted share of
/// the proof's wall time, in percent.
pub(super) fn stats(run: &Run) -> (BTreeMap<(&'static str, bool), Stat>, f64) {
    let top = top_level(run);
    let mut stats: BTreeMap<_, Stat> = BTreeMap::new();
    let mut accounted = 0.0;
    for span in run.spans.iter().filter(|span| Some(span.seq) != run.root) {
        let is_top = top.contains(&span.seq);
        if is_top {
            accounted += span.ms;
        }
        let stat = stats.entry((span.name, is_top)).or_default();
        stat.ms += span.ms;
        stat.telemetry = stat.telemetry.plus(span.telemetry);
        stat.count += 1;
        stat.exclusive = stat.exclusive.plus(span.exclusive);
        stat.waits += span.waits;
        if let Some(usage) = span.bridge {
            let total = stat.bridge.get_or_insert_default();
            total.minor_faults += usage.minor_faults;
            total.user_ms += usage.user_ms;
            total.system_ms += usage.system_ms;
        }
    }
    let gap = if run.total_ms > 0.0 {
        ((run.total_ms - accounted) / run.total_ms * 100.0).max(0.0)
    } else {
        0.0
    };
    (stats, gap)
}
