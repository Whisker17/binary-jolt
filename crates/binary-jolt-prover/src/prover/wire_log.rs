//! Collect completed proof ranges for byte-level compatibility and rejection tests.

use binary_jolt_transcript::schedule::{Item, Output};
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use std::sync::Arc;
use std::{cell::RefCell, thread::LocalKey};

thread_local! {
    static BIGINT: RefCell<Option<Vec<Arc<BigintRecordReduction>>>> = const { RefCell::new(None) };
    static RECORDING: RefCell<Option<Vec<Vec<Item>>>> = const { RefCell::new(None) };
}

/// Record each completed proof emitted on this thread, in completion order.
pub fn capture<R>(prove: impl FnOnce() -> R) -> (R, Vec<Vec<Item>>) {
    collect(&RECORDING, prove)
}

fn collect<T: 'static, R>(
    log: &'static LocalKey<RefCell<Option<Vec<T>>>>,
    prove: impl FnOnce() -> R,
) -> (R, Vec<T>) {
    struct Restore<T: 'static> {
        log: &'static LocalKey<RefCell<Option<Vec<T>>>>,
        prior: Option<Vec<T>>,
    }
    impl<T> Drop for Restore<T> {
        fn drop(&mut self) {
            self.log.set(self.prior.take());
        }
    }
    let _restore = Restore {
        log,
        prior: log.replace(Some(Vec::new())),
    };
    let result = prove();
    (result, log.take().unwrap_or_default())
}

pub(super) fn start() -> Output {
    RECORDING.with_borrow(|active| {
        if active.is_some() {
            Output::logged()
        } else {
            Output::default()
        }
    })
}

pub(super) fn finish(wire: &Output) {
    RECORDING.with_borrow_mut(|logs| {
        if let Some(logs) = logs {
            logs.push(wire.items().to_vec());
        }
    });
}

/// Retain completed reductions to project alternative pointer indicators into wire order.
pub fn capture_bigint<R>(prove: impl FnOnce() -> R) -> (R, Vec<Arc<BigintRecordReduction>>) {
    collect(&BIGINT, prove)
}

pub(crate) fn finish_bigint(reductions: &mut Vec<Arc<BigintRecordReduction>>) {
    BIGINT.with_borrow_mut(|active| {
        if let Some(log) = active {
            log.append(reductions);
        }
    });
}
