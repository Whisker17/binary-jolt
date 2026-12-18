//! A per-thread count of field multiplications and squarings, including those
//! performed by [`ProofPrime::pow`](super::ProofPrime::pow). Tests use it to hold
//! the verifier to its operation-count model. Conversions, reductions, and
//! operations in other lazy kernels are excluded.

use std::cell::Cell;

thread_local! {
    static MULTIPLICATIONS: Cell<u64> = const { Cell::new(0) };
}

#[inline]
pub(super) fn record() {
    MULTIPLICATIONS.set(MULTIPLICATIONS.get() + 1);
}

/// The multiplications on this thread since the last call, resetting the
/// count to zero.
pub fn take() -> u64 {
    MULTIPLICATIONS.replace(0)
}
