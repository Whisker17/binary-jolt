use crate::real_profile::allocator::CountingAllocator;
use std::{
    collections::BTreeMap,
    fmt::{Debug, Write as _},
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};
use tracing::{
    field::{Field, Visit},
    span::{Attributes, Id, Record},
    subscriber::SetGlobalDefaultError,
    Subscriber,
};
use tracing_subscriber::{
    layer::{Context, Layer, SubscriberExt},
    registry::{LookupSpan, Registry},
};

/// Opt-in inclusive wall intervals. Components can nest; do not sum them into
/// prover time. A global subscriber also observes scopes created by Rayon workers.
#[derive(Clone, Default)]
pub struct ComponentTiming(Arc<Mutex<BTreeMap<String, Measurement>>>);

#[derive(Default)]
pub struct Measurement {
    pub elapsed: Duration,
    pub count: u64,
    /// Process-wide live bytes at entry and exit; includes concurrent work and
    /// excludes allocations made while storing this interval. These are not peaks.
    pub live_bytes: Vec<[usize; 2]>,
}

struct Start {
    time: Instant,
    live_bytes: usize,
}

#[derive(Clone, Default)]
struct Labels(BTreeMap<String, String>);

impl Labels {
    fn key(&self, name: &str) -> String {
        let mut key = format!("span.{name}");
        for (field, value) in &self.0 {
            let _ = write!(key, "[{field}={value}]");
        }
        key
    }
}

impl Visit for Labels {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        if matches!(
            field.name(),
            "family"
                | "relation"
                | "tree"
                | "layer"
                | "member"
                | "columns"
                | "prefix_bytes"
                | "tensors"
                | "reads"
                | "support_cells"
                | "max_support_cells"
                | "banks"
                | "sheet"
                | "word"
                | "logical_rows"
                | "retained_rows"
                | "regions"
                | "slot_bits"
                | "retained_values"
                | "boxes"
        ) {
            let _ = self.0.insert(field.name().to_owned(), format!("{value:?}"));
        }
    }
}

struct Interval {
    key: String,
    labels: Labels,
    started: Option<Start>,
    depth: usize,
}

impl ComponentTiming {
    pub fn install() -> Result<Self, SetGlobalDefaultError> {
        let timing = Self::default();
        tracing::subscriber::set_global_default(Registry::default().with(timing.clone()))?;
        Ok(timing)
    }

    pub fn clear(&self) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Drains elapsed wall totals and entered interval counts after the sample.
    pub fn take(&self) -> BTreeMap<String, Measurement> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for ComponentTiming {
    fn on_new_span(&self, attributes: &Attributes<'_>, id: &Id, context: Context<'_, S>) {
        let Some(span) = context.span(id) else {
            return;
        };
        let name = attributes.metadata().name();
        if !name.starts_with("mext.") && !name.starts_with("rv64i.") {
            return;
        }
        let mut labels = span
            .parent()
            .and_then(|parent| {
                parent
                    .extensions()
                    .get::<Interval>()
                    .map(|interval| interval.labels.clone())
            })
            .unwrap_or_default();
        attributes.record(&mut labels);
        let key = labels.key(name);
        span.extensions_mut().insert(Interval {
            key,
            labels,
            started: None,
            depth: 0,
        });
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, context: Context<'_, S>) {
        let Some(span) = context.span(id) else {
            return;
        };
        let mut extensions = span.extensions_mut();
        let Some(interval) = extensions.get_mut::<Interval>() else {
            return;
        };
        values.record(&mut interval.labels);
        interval.key = interval.labels.key(span.name());
    }

    fn on_enter(&self, id: &Id, context: Context<'_, S>) {
        let Some(span) = context.span(id) else {
            return;
        };
        if span.name() == "mext.context" {
            return;
        }
        let mut extensions = span.extensions_mut();
        let Some(interval) = extensions.get_mut::<Interval>() else {
            return;
        };
        if interval.depth == 0 {
            interval.started = Some(Start {
                time: Instant::now(),
                live_bytes: CountingAllocator::live_bytes(),
            });
        }
        interval.depth += 1;
    }

    fn on_exit(&self, id: &Id, context: Context<'_, S>) {
        let Some(span) = context.span(id) else {
            return;
        };
        let mut extensions = span.extensions_mut();
        let Some(interval) = extensions.get_mut::<Interval>() else {
            return;
        };
        interval.depth = interval.depth.saturating_sub(1);
        if interval.depth != 0 {
            return;
        }
        let Some(started) = interval.started.take() else {
            return;
        };
        let elapsed = started.time.elapsed();
        let live_bytes = [started.live_bytes, CountingAllocator::live_bytes()];
        let mut totals = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let total = totals.entry(interval.key.clone()).or_default();
        total.elapsed += elapsed;
        total.count += 1;
        total.live_bytes.push(live_bytes);
    }
}
