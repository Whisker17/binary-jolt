//! The per-thread modulus lease: nesting, unwinding, unleased threads, leased
//! pools, and concurrent proofs under different moduli.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test fixtures and assertions fail by panicking"
)]

use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::thread;

use binary_jolt_integer::{LeaseError, Modulus, Residue};
use jolt_field::Ring;
use num_bigint::BigUint;
use num_traits::One;
use rayon::prelude::*;

const GENERIC_Q: u128 = (1 << 118) - 5;
const PROTH_Q: u128 = (18_014_398_509_481_932 << 64) | 1;
const LEASE_MESSAGE: &str = "Residue arithmetic outside a modulus lease on this thread";

fn modulus(q: u128) -> Modulus {
    Modulus::new(q).unwrap()
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(ToString::to_string))
        .unwrap_or_default()
}

// keep: (e) nested leases fail without clearing the active modulus
#[test]
fn nested_lease_is_an_error_and_the_outer_lease_survives() {
    let outer = modulus(GENERIC_Q);
    let inner = modulus(PROTH_Q);
    outer
        .with_lease(|fq| {
            assert_eq!(
                inner.with_lease(|_| ()),
                Err(LeaseError::Nested { active: GENERIC_Q })
            );
            assert_eq!(
                fq.to_canonical(Residue::from_u64(6) * Residue::from_u64(7)),
                42
            );
        })
        .unwrap();
    inner.with_lease(|_| ()).unwrap();
}

// keep: (a) lease cleanup after unwinding
#[test]
fn lease_ends_when_its_closure_unwinds() {
    let leased = modulus(GENERIC_Q);
    let unwound = catch_unwind(|| leased.with_lease(|_| panic!("closure failed")));
    assert!(unwound.is_err());
    let message = catch_unwind(Residue::<'static>::one).unwrap_err();
    assert!(panic_message(message.as_ref()).contains(LEASE_MESSAGE));
    leased.with_lease(|_| ()).unwrap();
}

// keep: (e) unleased threads cannot use leased residues
#[test]
fn operator_on_an_unleased_thread_panics_with_the_lease_message() {
    modulus(GENERIC_Q)
        .with_lease(|fq| {
            let (a, b) = (fq.from_u64(3), fq.from_u64(4));
            let joined = thread::scope(|scope| scope.spawn(move || a * b).join());
            let message = panic_message(joined.unwrap_err().as_ref());
            assert!(message.contains(LEASE_MESSAGE), "{message}");
        })
        .unwrap();
}

// keep: (e) global Rayon workers cannot use leased residues
#[test]
fn global_rayon_worker_holds_no_lease() {
    modulus(GENERIC_Q)
        .with_lease(|fq| {
            let a = fq.from_u64(5);
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                rayon::scope(|scope| scope.spawn(move |_| assert!(!(a + a).is_zero())));
            }));
            assert!(outcome.is_err());
        })
        .unwrap();
}

// keep: (a) leased residues work on leased pool workers
#[test]
fn lease_pool_workers_compute_under_the_lease() {
    let q = GENERIC_Q;
    let values: Vec<u64> = (1..=4096).collect();
    let expected = values
        .iter()
        .map(|&v| BigUint::from(v) * BigUint::from(v))
        .sum::<BigUint>()
        % BigUint::from(q);
    modulus(q)
        .with_lease(|fq| {
            let residues: Vec<Residue<'_>> = values.iter().map(|&v| fq.from_u64(v)).collect();
            let pool = fq.lease_pool(4).unwrap();
            let sum: Residue<'_> = pool.install(|| residues.par_iter().map(|x| *x * *x).sum());
            assert_eq!(BigUint::from(fq.to_canonical(sum)), expected);
        })
        .unwrap();
}

// keep: (a) concurrent leases isolate moduli
#[test]
fn concurrent_proofs_use_their_own_moduli() {
    let cases = [GENERIC_Q, PROTH_Q, u128::MAX - 158];
    let results: Vec<u128> = thread::scope(|scope| {
        let handles: Vec<_> = cases
            .iter()
            .map(|&q| {
                scope.spawn(move || {
                    modulus(q)
                        .with_lease(|fq| {
                            let base = Residue::from_u128(u128::MAX);
                            let product = (0..1000).fold(Residue::one(), |acc, _| acc * base);
                            fq.to_canonical(product)
                        })
                        .unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (q, result) in cases.iter().zip(results) {
        let expected = BigUint::from(u128::MAX).modpow(&BigUint::from(1000u32), &BigUint::from(*q));
        assert_eq!(BigUint::from(result), expected);
    }
}
