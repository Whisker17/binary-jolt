//! The library's moduli against the Xbigint prime slots that its words name.
#![expect(clippy::unwrap_used, reason = "assigned slots")]

use binary_jolt_secp256k1::p256::{N as P256_N, P as P256_P};
use binary_jolt_secp256k1::{N, P};
use binary_jolt_xbigint::BigintFlavour;

// keep: (d) curve modulus slots match the Xbigint instruction catalogue
#[test]
fn moduli_match_the_catalogue() {
    for (slot, modulus) in [(0, P), (1, N), (2, P256_P), (3, P256_N)] {
        for inverse in [false, true] {
            let flavour = BigintFlavour::from_slot(slot, inverse).unwrap();
            assert_eq!(
                flavour.modulus(),
                modulus.0,
                "slot {slot} inverse {inverse}"
            );
        }
    }
}
