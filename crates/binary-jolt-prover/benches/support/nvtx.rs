use nvtx::{LocalRange, Str};
use std::{
    cell::RefCell,
    fmt::{Debug, Write as _},
};
use tracing::{
    field::{Field, Visit},
    span::{Attributes, Id},
    Subscriber,
};
use tracing_subscriber::{layer::Context, registry::LookupSpan, Layer};

pub(super) struct Nvtx;
struct Label(String);

thread_local! {
    // NVTX push/pop ranges must enter and leave on the executing OS thread.
    static RANGES: RefCell<Vec<LocalRange>> = const { RefCell::new(Vec::new()) };
}

impl Visit for Label {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        let _ = write!(self.0, " {}={value:?}", field.name());
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Nvtx {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            let mut label = Label(span.name().to_owned());
            attrs.record(&mut label);
            span.extensions_mut().insert(label);
        }
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            if let Some(label) = span.extensions().get::<Label>() {
                RANGES.with_borrow_mut(|ranges| {
                    ranges.push(LocalRange::new(Str::from_str_lossy(&label.0)));
                });
            }
        }
    }

    fn on_exit(&self, _id: &Id, _ctx: Context<'_, S>) {
        RANGES.with_borrow_mut(|ranges| {
            drop(ranges.pop());
        });
    }
}
