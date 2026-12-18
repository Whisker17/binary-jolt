//! Whole-session inventory uses the benchmark's capacity laws and error boundary.
#![cfg(feature = "test-utils")]
#![expect(clippy::unwrap_used, reason = "fixture failures are test failures")]

#[expect(
    dead_code,
    reason = "only the inventory validation boundary is under test"
)]
#[path = "../benches/support/inventory.rs"]
mod inventory;

#[expect(
    dead_code,
    reason = "the fixture also supports unrelated benchmark configurations"
)]
#[path = "../benches/support/witness.rs"]
mod witness;

use binary_jolt_verifier::whir::WhirBits;
use inventory::{Inventory, InventoryError};
use witness::{TraceFixture, WitnessFixture};

fn small_inventory() -> Inventory {
    let fixture = WitnessFixture::from_trace(TraceFixture::<WhirBits>::looped(6).unwrap()).unwrap();
    Inventory::pipeline(&fixture.witness, true).unwrap()
}

#[test]
fn whole_inventory_accepts_spec_commitment_capacities() {
    let inventory = small_inventory();
    // At t=6 the codeword is 4 KiB, the tree has 31 digests, and the bridge has 64 native 16-byte elements.
    assert_eq!(
        inventory.validate(&[(4096, 16), (992, 16), (1024, 88)], 0),
        Ok(())
    );
}

#[test]
fn whole_inventory_rejects_unexplained_trace_sized_event_and_overflow() {
    let inventory = small_inventory();
    let event = ((1 << 20) + 1, 88);
    assert_eq!(
        inventory.validate(&[event], 0),
        Err(InventoryError::Unexplained {
            entry: 0,
            bytes: event.0,
            phase: event.1
        }),
    );
    assert_eq!(
        inventory.validate(&[], 1),
        Err(InventoryError::Overflow { events: 1 })
    );
}
