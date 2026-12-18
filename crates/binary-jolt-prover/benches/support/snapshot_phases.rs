use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
    time::Instant,
};
use tracing::{span::Id, Subscriber};
use tracing_subscriber::{
    layer::{Context, Layer},
    registry::LookupSpan,
};

#[derive(Clone, Default)]
pub(super) struct Phases(Arc<Mutex<BTreeMap<String, f64>>>);
struct Interval {
    start: Instant,
    children: f64,
}
impl Phases {
    pub(super) fn take(&self) -> BTreeMap<String, f64> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}
impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Phases {
    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            if span.name() != "whir.site" {
                span.extensions_mut().insert(Interval {
                    start: Instant::now(),
                    children: 0.0,
                });
            }
        }
    }
    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else { return };
        let Some(interval) = span.extensions_mut().remove::<Interval>() else {
            return;
        };
        let elapsed = interval.start.elapsed().as_secs_f64();
        *self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(span.name().into())
            .or_default() += elapsed - interval.children;
        for parent in span.scope().skip(1) {
            if let Some(interval) = parent.extensions_mut().get_mut::<Interval>() {
                interval.children += elapsed;
                break;
            }
        }
    }
}
