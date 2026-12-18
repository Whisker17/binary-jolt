//! The host errors a backend's [`RoundBackend::scope`](super::RoundBackend::scope)
//! returns, and the one walk of the error tree they form.
//!
//! A backend sees only the host error type `H` and its own error `B`: it asks
//! `H` for the cause it nominates as a request refusal, and wraps its own
//! settlement failures through `H`, so it never names the sum-check or
//! message types of the members it runs.

use crate::outer::f2::OuterError;
use crate::pair_sum::PairBackendError;
use jolt_field::F128;
use jolt_sumcheck::SumcheckError;
use std::error::Error as StdError;

/// A host error ending a round scope over backend errors `B`.
pub trait RoundScopeError<B>: StdError + Send + Sync + Sized + 'static
where
    B: StdError + Send + Sync + 'static,
{
    /// The direct cause a backend may classify as its own request refusal.
    /// It is never searched for deeper in the error, so an earlier cleanup
    /// failure is not taken for the refusal that ended this scope.
    fn refusal_cause(&self) -> Option<&(dyn StdError + 'static)>;

    /// The error, beneath `cleanup`, the failure to settle after it.
    fn with_cleanup(self, cleanup: B) -> Self;

    /// The error of a call that returned, raised when settling what it left
    /// behind failed.
    fn teardown(cause: B) -> Self;
}

impl<B: StdError + Send + Sync + 'static> RoundScopeError<B> for OuterError {
    fn refusal_cause(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Backend(cause) => Some(cause.as_ref()),
            _ => None,
        }
    }

    fn with_cleanup(self, cleanup: B) -> Self {
        Self::Cleanup {
            original: Box::new(self),
            cleanup: Box::new(cleanup),
        }
    }

    fn teardown(cause: B) -> Self {
        Self::Backend(Box::new(cause))
    }
}

/// An engine call's error nominates no refusal: the engine's own refusals and
/// the members' message checks are host errors, and a backend request error
/// reaches it already settled.
impl<B: StdError + Send + Sync + 'static> RoundScopeError<B> for SumcheckError<F128> {
    fn refusal_cause(&self) -> Option<&(dyn StdError + 'static)> {
        None
    }

    fn with_cleanup(self, cleanup: B) -> Self {
        Self::backend(OuterError::Cleanup {
            original: Box::new(OuterError::Backend(Box::new(self))),
            cleanup: Box::new(cleanup),
        })
    }

    fn teardown(cause: B) -> Self {
        Self::backend(cause)
    }
}

/// Visits `error` and every error beneath it, each once: both sides of each
/// [`OuterError::Cleanup`] and the cause of
/// their `Backend` variants explicitly, and the [`StdError::source`] chain of
/// every other error. The visited errors are the tree's own objects, for
/// downcasting.
pub fn visit_scope_causes(
    error: &(dyn StdError + 'static),
    visit: &mut dyn FnMut(&(dyn StdError + 'static)),
) {
    visit(error);
    type Cause<'a> = Option<&'a (dyn StdError + 'static)>;
    let (original, beneath): (Cause<'_>, Cause<'_>) = match error.downcast_ref() {
        Some(OuterError::Backend(cause)) => (None, Some(cause.as_ref())),
        Some(OuterError::Cleanup { original, cleanup }) => {
            (Some(original.as_ref()), Some(cleanup.as_ref()))
        }
        _ => (None, error.source()),
    };
    let (original, beneath) = match error.downcast_ref::<PairBackendError>() {
        Some(PairBackendError::Backend(cause)) => {
            (None, Some(cause.as_ref() as &(dyn StdError + 'static)))
        }
        Some(PairBackendError::Cleanup { original, cleanup }) => (
            Some(original.as_ref() as &(dyn StdError + 'static)),
            Some(cleanup.as_ref() as &(dyn StdError + 'static)),
        ),
        _ => (original, beneath),
    };
    for error in original.into_iter().chain(beneath) {
        visit_scope_causes(error, visit);
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "a failed fixture fails the test")]
mod tests {
    use super::*;
    use crate::BinaryJoltKernelError;
    use std::fmt;

    /// A leaf error told apart by its tag.
    #[derive(Debug, PartialEq, Eq)]
    struct Leaf(u8);

    impl fmt::Display for Leaf {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "leaf {}", self.0)
        }
    }

    impl StdError for Leaf {}

    fn leaves(error: &(dyn StdError + 'static)) -> Vec<u8> {
        let mut found = Vec::new();
        visit_scope_causes(error, &mut |error| {
            if let Some(Leaf(tag)) = error.downcast_ref() {
                found.push(*tag);
            }
        });
        found
    }

    #[test]
    fn nested_cleanups_visit_every_branch_once() {
        let inner = <OuterError as RoundScopeError<Leaf>>::with_cleanup(
            <OuterError as RoundScopeError<Leaf>>::teardown(Leaf(1)),
            Leaf(2),
        );
        let outer = <OuterError as RoundScopeError<Leaf>>::with_cleanup(
            OuterError::Backend(Box::new(inner)),
            Leaf(3),
        );
        let root = SumcheckError::<F128>::backend(BinaryJoltKernelError::from(outer));
        assert_eq!(leaves(&root), [1, 2, 3]);
    }

    #[test]
    fn pair_construction_cleanup_visits_every_cause_and_preserves_direct_refusal() {
        let original = <PairBackendError as RoundScopeError<Leaf>>::teardown(Leaf(4));
        assert_eq!(
            RoundScopeError::<Leaf>::refusal_cause(&original)
                .unwrap()
                .downcast_ref(),
            Some(&Leaf(4))
        );
        let error = <PairBackendError as RoundScopeError<Leaf>>::with_cleanup(original, Leaf(5));
        assert!(RoundScopeError::<Leaf>::refusal_cause(&error).is_none());
        assert_eq!(leaves(&error), [4, 5]);
        let host = PairBackendError::Dimension {
            rounds: 0,
            limit: 64,
        };
        assert!(RoundScopeError::<Leaf>::refusal_cause(&host).is_none());
    }

    fn beneath_cleanup(error: &SumcheckError<F128>) -> Option<(&SumcheckError<F128>, &Leaf)> {
        let SumcheckError::Backend { source } = error else {
            return None;
        };
        let OuterError::Cleanup { original, cleanup } = source.downcast_ref()? else {
            return None;
        };
        let OuterError::Backend(original) = &**original else {
            return None;
        };
        Some((original.downcast_ref()?, cleanup.downcast_ref()?))
    }

    #[test]
    fn sumcheck_cleanup_and_teardown_keep_their_shape() {
        let original = SumcheckError::<F128>::RoundCheckFailed {
            round: 4,
            expected: F128::from_raw(1),
            actual: F128::from_raw(2),
        };
        let cleaned =
            <SumcheckError<F128> as RoundScopeError<Leaf>>::with_cleanup(original, Leaf(7));
        let (original, cleanup) = beneath_cleanup(&cleaned).unwrap();
        assert!(matches!(
            original,
            SumcheckError::<F128>::RoundCheckFailed { round: 4, .. }
        ));
        assert_eq!(cleanup, &Leaf(7));
        assert_eq!(leaves(&cleaned), [7]);
        let torn = <SumcheckError<F128> as RoundScopeError<Leaf>>::teardown(Leaf(8));
        assert_eq!(leaves(&torn), [8]);
        assert!(RoundScopeError::<Leaf>::refusal_cause(&torn).is_none());
    }

    #[test]
    fn refusal_causes_are_direct() {
        let backend = <OuterError as RoundScopeError<Leaf>>::teardown(Leaf(3));
        let cause = RoundScopeError::<Leaf>::refusal_cause(&backend).unwrap();
        assert_eq!(cause.downcast_ref(), Some(&Leaf(3)));
        let cleaned = <OuterError as RoundScopeError<Leaf>>::with_cleanup(backend, Leaf(4));
        assert!(RoundScopeError::<Leaf>::refusal_cause(&cleaned).is_none());
        let canonical = OuterError::Cycles { cycles: 3 };
        assert!(RoundScopeError::<Leaf>::refusal_cause(&canonical).is_none());
    }
}
