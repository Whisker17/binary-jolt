use super::{BinaryJoltProverError, PcsDispatchError};
use crate::state::ProofScope;
use std::cell::RefCell;

type FinishOpening =
    Box<dyn FnOnce(Option<&BinaryJoltProverError>) -> Result<(), PcsDispatchError>>;

thread_local! {
    static OPENINGS: RefCell<Vec<(ProofScope, Option<FinishOpening>)>> = const { RefCell::new(Vec::new()) };
}

/// Verifies the thread-local opening stack is empty and drops any retained
/// buffer capacity so no peak stack capacity carries across requests.
pub(crate) fn shrink_openings_stack() -> Result<(), &'static str> {
    OPENINGS.with(|cell| {
        let mut stack = cell
            .try_borrow_mut()
            .map_err(|_| "opening stack still borrowed during request cleanup")?;
        if !stack.is_empty() {
            return Err("opening stack non-empty during request cleanup");
        }
        *stack = Vec::new();
        Ok(())
    })
}

impl ProofScope {
    /// The scope supplied by the caller of the synchronous opening group.
    pub fn opening_scope() -> Option<Self> {
        OPENINGS.with_borrow(|stack| stack.last().map(|(scope, _)| *scope))
    }

    /// Defer the backend's completion check until the synchronous BitZ and
    /// advice openings return. A standalone trace opening finishes immediately.
    pub fn finish_after_openings(
        self,
        finish: impl FnOnce(Option<&BinaryJoltProverError>) -> Result<(), PcsDispatchError> + 'static,
    ) -> Result<(), PcsDispatchError> {
        let standalone = OPENINGS.with_borrow_mut(|stack| {
            if let Some((_, slot @ None)) = stack.last_mut().filter(|(scope, _)| *scope == self) {
                *slot = Some(Box::new(finish));
                None
            } else {
                Some(finish)
            }
        });
        standalone.map_or(Ok(()), |finish| finish(None))
    }

    /// Run the trace and all dependent openings under one completion check.
    pub fn open_all<R>(
        self,
        open: impl FnOnce() -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        struct Scope;
        impl Drop for Scope {
            fn drop(&mut self) {
                OPENINGS.with_borrow_mut(|stack| drop(stack.pop()));
            }
        }
        OPENINGS.with_borrow_mut(|stack| stack.push((self, None)));
        let _scope = Scope;
        let result = open();
        if let Some(finish) =
            OPENINGS.with_borrow_mut(|stack| stack.last_mut().and_then(|(_, slot)| slot.take()))
        {
            let _finish = tracing::info_span!("rv64i.open.finish").entered();
            let checked = finish(result.as_ref().err());
            if result.is_ok() {
                checked.map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)))?;
            }
        }
        result
    }
}
