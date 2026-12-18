#![cfg_attr(
    test,
    expect(
        clippy::panic,
        clippy::unwrap_used,
        reason = "fixture setup failures and unexpected outcomes fail the enclosing test"
    )
)]

use std::{
    any::Any,
    cell::RefCell,
    marker::PhantomData,
    mem,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    thread,
};

pub mod elf;
pub use elf::{decode_with_mode, decode_with_profile};

mod program;
pub use program::{AsDeclaredProgram, BinaryJoltProgram, DeclaredProgram, ProgramProfileError};

mod source_trace;
pub use source_trace::segment;
#[cfg(feature = "transpile-experimental")]
pub mod transpile;

#[cfg(feature = "trace-timing")]
pub use source_trace::{measure_source, SourceMeasurements};
pub use source_trace::{
    KeccakTrace, SourceChunk, SourceChunkSink, SourceSinkError, SourceTracerBackend,
};

type PanicSink = Arc<dyn Fn(&'static str) + Send + Sync>;

static ACTIVE_WORKER_PANIC_SCOPES: AtomicUsize = AtomicUsize::new(0);
static NEXT_WORKER_PANIC_SCOPE: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static WORKER_PANIC_SINKS: RefCell<Vec<(u64, Option<PanicSink>)>> =
        const { RefCell::new(Vec::new()) };
}

/// Installs a thread-scoped sink for internal tracer worker panics that
/// fallback paths otherwise turn into errors or `None`.
///
/// Scopes are stacked per thread with unique tokens so out-of-order drops
/// never clear or restore over a live sibling scope. Child threads inherit a
/// scope only when the spawner captures and enters [`WorkerPanicContext`].
pub struct WorkerPanicScope {
    token: u64,
    _not_send: PhantomData<*const ()>,
}

impl WorkerPanicScope {
    pub fn enter(sink: impl Fn(&'static str) + Send + Sync + 'static) -> Self {
        Self::enter_entry(Some(Arc::new(sink)))
    }

    /// Masks any enclosing [`WorkerPanicScope`] on the current thread until
    /// dropped so independent work started on this thread cannot inherit it.
    pub fn suppress() -> Self {
        Self::enter_entry(None)
    }

    fn enter_entry(sink: Option<PanicSink>) -> Self {
        let token = NEXT_WORKER_PANIC_SCOPE.fetch_add(1, Ordering::Relaxed);
        WORKER_PANIC_SINKS.with(|sinks| sinks.borrow_mut().push((token, sink)));
        let _ = ACTIVE_WORKER_PANIC_SCOPES.fetch_add(1, Ordering::Release);
        Self {
            token,
            _not_send: PhantomData,
        }
    }
}

impl Drop for WorkerPanicScope {
    fn drop(&mut self) {
        let _ = WORKER_PANIC_SINKS.try_with(|sinks| {
            let mut sinks = sinks.borrow_mut();
            if let Some(position) = sinks.iter().rposition(|(token, _)| *token == self.token) {
                let _ = sinks.remove(position);
            }
        });
        let _ = ACTIVE_WORKER_PANIC_SCOPES.fetch_sub(1, Ordering::Release);
    }
}

/// Capturable handle to the current thread's active [`WorkerPanicScope`],
/// for propagating a request's panic sink exclusively to its own child threads.
#[derive(Clone, Default)]
pub struct WorkerPanicContext {
    sink: Option<PanicSink>,
}

impl WorkerPanicContext {
    pub fn current() -> Self {
        if ACTIVE_WORKER_PANIC_SCOPES.load(Ordering::Acquire) == 0 {
            return Self { sink: None };
        }
        let sink = WORKER_PANIC_SINKS
            .try_with(|sinks| {
                sinks
                    .borrow()
                    .last()
                    .and_then(|(_, sink)| sink.as_ref().map(Arc::clone))
            })
            .ok()
            .flatten();
        Self { sink }
    }

    pub fn in_scope<R>(&self, run: impl FnOnce() -> R) -> R {
        if let Some(sink) = self.sink.as_ref().map(Arc::clone) {
            let _scope = WorkerPanicScope::enter_entry(Some(sink));
            run()
        } else {
            run()
        }
    }
}

pub(crate) fn record_worker_panic(message: &'static str) {
    if let Some(sink) = WorkerPanicContext::current().sink {
        sink(message);
    }
}

pub(crate) fn dispose_panic_payload(payload: Box<dyn Any + Send>) {
    if thread::panicking() {
        mem::forget(payload);
        return;
    }
    if let Err(double_payload) = catch_unwind(AssertUnwindSafe(move || drop(payload))) {
        mem::forget(double_payload);
    }
}

#[cfg(test)]
mod worker_panic_tests {
    use std::{
        sync::{Arc, Barrier, Mutex, PoisonError},
        thread,
    };

    use super::{record_worker_panic, WorkerPanicContext, WorkerPanicScope};

    fn push_sink(log: &Arc<Mutex<Vec<&'static str>>>) -> impl Fn(&'static str) + Send + Sync {
        let log = Arc::clone(log);
        move |message| {
            log.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(message);
        }
    }

    // keep: (b) WorkerPanicScope delivers recorded worker panics and restores prior state on drop
    #[test]
    fn worker_panic_scope_records_and_restores() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        {
            let _scope = WorkerPanicScope::enter(push_sink(&seen));
            record_worker_panic("scope test panic");
        }
        record_worker_panic("after scope drop");
        let seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(*seen, vec!["scope test panic"]);
    }

    // keep: (a) WorkerPanicScope handles out-of-order drops and isolates concurrent threads
    #[test]
    fn worker_panic_scope_handles_out_of_order_drop_and_isolates_threads() {
        let log_a = Arc::new(Mutex::new(Vec::new()));
        let log_b = Arc::new(Mutex::new(Vec::new()));
        let scope_a = WorkerPanicScope::enter(push_sink(&log_a));
        let scope_b = WorkerPanicScope::enter(push_sink(&log_b));
        drop(scope_a);
        record_worker_panic("while b active");
        drop(scope_b);
        record_worker_panic("after both dropped");
        assert!(log_a
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty());
        assert_eq!(
            *log_b.lock().unwrap_or_else(PoisonError::into_inner),
            vec!["while b active"]
        );

        let req_a = Arc::new(Mutex::new(Vec::new()));
        let req_b = Arc::new(Mutex::new(Vec::new()));
        let barrier = Arc::new(Barrier::new(2));
        thread::scope(|scope| {
            let req_a_ref = Arc::clone(&req_a);
            let b1 = Arc::clone(&barrier);
            let h1 = scope.spawn(move || {
                let _scope = WorkerPanicScope::enter(push_sink(&req_a_ref));
                let ctx = WorkerPanicContext::current();
                let _ = b1.wait();
                let child = thread::spawn(move || {
                    ctx.in_scope(|| record_worker_panic("a child"));
                });
                child.join().unwrap();
                let _ = b1.wait();
            });
            let req_b_ref = Arc::clone(&req_b);
            let b2 = Arc::clone(&barrier);
            let h2 = scope.spawn(move || {
                let _ = b2.wait();
                record_worker_panic("unscoped thread");
                {
                    let _scope = WorkerPanicScope::enter(push_sink(&req_b_ref));
                    record_worker_panic("b own");
                }
                let _ = b2.wait();
            });
            h1.join().unwrap();
            h2.join().unwrap();
        });
        assert_eq!(
            *req_a.lock().unwrap_or_else(PoisonError::into_inner),
            vec!["a child"]
        );
        assert_eq!(
            *req_b.lock().unwrap_or_else(PoisonError::into_inner),
            vec!["b own"]
        );
    }

    // keep: (a) WorkerPanicScope::suppress masks the current thread and restores on drop
    #[test]
    fn worker_panic_scope_suppress_blocks_same_thread_inheritance() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let _outer = WorkerPanicScope::enter(push_sink(&log));
        let captured_before = WorkerPanicContext::current();
        {
            let _masked = WorkerPanicScope::suppress();
            record_worker_panic("masked same thread");
            let nested_ctx = WorkerPanicContext::current();
            nested_ctx.in_scope(|| record_worker_panic("masked child"));
            captured_before.in_scope(|| record_worker_panic("pre-existing child"));
        }
        record_worker_panic("after suppress drop");
        assert_eq!(
            *log.lock().unwrap_or_else(PoisonError::into_inner),
            vec!["pre-existing child", "after suppress drop"]
        );
    }
}
