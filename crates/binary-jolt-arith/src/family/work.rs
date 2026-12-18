//! Test-only counters for retained and unified layout searches.
use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Default)]
struct Counters {
    layout_searches: AtomicU64,
    unified_searches: AtomicU64,
}
thread_local! {
    static ACTIVE: RefCell<Option<Arc<Counters>>> = const { RefCell::new(None) };
}

/// Records layout searches while this scope is active on its thread.
pub struct WorkScope {
    counters: Arc<Counters>,
    previous: Option<Arc<Counters>>,
    thread: PhantomData<Rc<()>>,
}
impl WorkScope {
    pub fn new() -> Self {
        let counters = Arc::new(Counters::default());
        let previous = ACTIVE.with(|slot| slot.replace(Some(counters.clone())));
        Self {
            counters,
            previous,
            thread: PhantomData,
        }
    }
    pub fn retained_layout_searches(&self) -> u64 {
        self.counters.layout_searches.load(Ordering::Relaxed)
    }

    pub fn unified_layout_searches(&self) -> u64 {
        self.counters.unified_searches.load(Ordering::Relaxed)
    }
}
impl Default for WorkScope {
    fn default() -> Self {
        Self::new()
    }
}
impl Drop for WorkScope {
    fn drop(&mut self) {
        drop(ACTIVE.with(|slot| slot.replace(self.previous.take())));
    }
}
pub fn record_retained_layout_search() {
    ACTIVE.with(|slot| {
        if let Some(counters) = slot.borrow().as_ref() {
            let _ = counters.layout_searches.fetch_add(1, Ordering::Relaxed);
        }
    });
}

pub(crate) fn unified_layout_search() {
    ACTIVE.with(|slot| {
        if let Some(counters) = slot.borrow().as_ref() {
            let _ = counters.unified_searches.fetch_add(1, Ordering::Relaxed);
        }
    });
}
