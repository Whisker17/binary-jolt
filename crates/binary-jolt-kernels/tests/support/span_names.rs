//! The phase spans a member opens on the calling thread.

use std::sync::{Arc, Mutex, PoisonError};

use tracing::span::{Attributes, Id};
use tracing::Subscriber;
use tracing_subscriber::layer::{Context, Layer, SubscriberExt as _};
use tracing_subscriber::registry::{LookupSpan, Registry};

struct Names(Arc<Mutex<Vec<&'static str>>>);

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Names {
    fn on_new_span(&self, attributes: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(attributes.metadata().name());
    }
}

/// Each name starting with `prefix` among the spans opened on this thread while
/// `run` runs, with how many opened, in the order each first opened.
pub fn span_counts(prefix: &str, run: impl FnOnce()) -> Vec<(&'static str, usize)> {
    let names = Arc::new(Mutex::new(Vec::new()));
    let subscriber = Registry::default().with(Names(Arc::clone(&names)));
    tracing::subscriber::with_default(subscriber, run);
    let names = std::mem::take(&mut *names.lock().unwrap_or_else(PoisonError::into_inner));
    let mut counts: Vec<(&'static str, usize)> = Vec::new();
    for name in names.into_iter().filter(|name| name.starts_with(prefix)) {
        match counts.iter_mut().find(|(each, _)| *each == name) {
            Some((_, count)) => *count += 1,
            None => counts.push((name, 1)),
        }
    }
    counts
}
