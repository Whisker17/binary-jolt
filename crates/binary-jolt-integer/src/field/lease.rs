//! The per-thread modulus lease behind the context-free trait impls.
//!
//! jolt-algebra's `Ring` needs `one()`, `from_u64` and operators that take no
//! modulus, and a [`Residue<'q>`] does not store one. [`Modulus::with_lease`]
//! installs q in a thread-local slot for the duration of a closure; the trait
//! impls in `algebra.rs` read it. A thread holds at most one lease, so
//! concurrent proofs with different moduli run on different threads, and a
//! nested lease on the same thread is an error rather than a silent switch.
//!
//! Native parallel work runs on a `LeasePool`, whose worker threads install the
//! same modulus when they start. A rayon worker of any other pool holds no
//! lease, so a residue operator reached there panics with a message naming
//! the cause instead of computing modulo a stale q.
//!
//! The brand `'q` is fresh per lease, so a residue from one lease cannot be
//! named under another. Two holes remain, both outside the type system:
//! code that spells `Residue<'static>` builds residues through `One::one` or
//! `Ring::from_u64` with no lease brand at all (`scripts/check_style_invariants.py`
//! rejects that spelling outside this crate), and a scoped thread spawned
//! inside lease A that opens its own lease B could apply B's operators to a
//! residue it borrowed from A.

use std::cell::Cell;

#[cfg(not(target_os = "zkvm"))]
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};
use thiserror::Error;

use super::{Brand, Modulus, ProofPrime};

thread_local! {
    static LEASE: Cell<Option<Modulus>> = const { Cell::new(None) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum LeaseError {
    #[error("this thread already holds a modulus lease for q = {active}")]
    Nested { active: u128 },
}

/// Clears the thread's lease when the closure returns or unwinds.
struct LeaseGuard;

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        LEASE.set(None);
    }
}

impl Modulus {
    /// Installs this modulus as the current thread's lease and runs `f` with a
    /// freshly branded [`ProofPrime`]. The lease ends when `f` returns or
    /// unwinds. Fails without running `f` when the thread already holds one.
    pub fn with_lease<R>(
        &self,
        f: impl for<'q> FnOnce(ProofPrime<'q>) -> R,
    ) -> Result<R, LeaseError> {
        if let Some(active) = LEASE.get() {
            return Err(LeaseError::Nested { active: active.q });
        }
        LEASE.set(Some(*self));
        let _guard = LeaseGuard;
        Ok(self.with_proof_prime(f))
    }
}

/// The leased modulus, or `None` outside a lease.
#[inline]
pub(super) fn leased() -> Option<Modulus> {
    LEASE.get()
}

/// The leased [`ProofPrime`]. Panics outside a lease: reaching a residue
/// operator on an unleased thread is a programming error, never a function
/// of proof bytes.
#[inline]
#[expect(
    clippy::panic,
    reason = "a missing lease is a caller bug, not a proof-byte failure"
)]
pub(super) fn prime<'q>() -> ProofPrime<'q> {
    let Some(modulus) = LEASE.get() else {
        panic!(
            "Residue arithmetic outside a modulus lease on this thread; \
             run it under Modulus::with_lease or inside a LeasePool"
        );
    };
    ProofPrime {
        modulus,
        brand: Brand::default(),
    }
}

/// A rayon pool whose workers hold the lease of one [`ProofPrime<'q>`], so
/// residue operators work inside [`LeasePool::install`] and its parallel
/// iterators.
#[cfg(not(target_os = "zkvm"))]
#[derive(Debug)]
pub struct LeasePool<'q> {
    pool: ThreadPool,
    brand: Brand<'q>,
}

#[cfg(not(target_os = "zkvm"))]
impl<'q> ProofPrime<'q> {
    /// A pool of `threads` workers (rayon's default count for 0) that hold
    /// this modulus's lease for their whole lifetime.
    pub fn lease_pool(&self, threads: usize) -> Result<LeasePool<'q>, ThreadPoolBuildError> {
        let modulus = self.modulus;
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("fq-lease-{index}"))
            .start_handler(move |_| LEASE.set(Some(modulus)))
            .exit_handler(|_| LEASE.set(None))
            .build()?;
        Ok(LeasePool {
            pool,
            brand: Brand::default(),
        })
    }
}

#[cfg(not(target_os = "zkvm"))]
impl LeasePool<'_> {
    /// Runs `f` on a leased worker; parallel iterators inside it stay on
    /// this pool.
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.pool.install(f)
    }
}
