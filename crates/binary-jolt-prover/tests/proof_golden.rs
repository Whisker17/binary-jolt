#![cfg(feature = "test-utils")]
#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

#[expect(
    dead_code,
    reason = "the guest corpus table is used by the real-program tests and benches, not here"
)]
#[path = "support/real_programs.rs"]
mod real_programs;

#[path = "proof_golden/keccak_family.rs"]
mod keccak_family;

#[path = "support/segment_replay.rs"]
mod segment_replay;

#[path = "proof_golden/sha3.rs"]
mod golden_values;

#[expect(
    dead_code,
    reason = "shared RV64I assembler includes instructions beyond this fixture"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;

#[path = "../benches/support/production.rs"]
mod production;

#[path = "proof_golden/ingress.rs"]
mod ingress;

#[path = "proof_golden/cpu_routes.rs"]
mod cpu_routes;
#[path = "proof_golden/fixtures.rs"]
mod fixtures;

// CUDA CI and qualification select these cases by their full test names, so each case keeps a
// root delegate; its contract is documented at the implementation.

#[test]
fn default_parameter_set_is_pinned() {
    cpu_routes::default_parameter_set_is_pinned();
}

#[macro_use]
#[path = "proof_golden/cases.rs"]
mod cases;

macro_rules! delegate {
    ($($name:ident,)*) => {$(
        #[test]
        fn $name() {
            cpu_routes::$name();
        }
    )*};
}
native_goldens!(delegate);

#[test]
fn concurrent_proofs_match_their_sequential_proofs() {
    cpu_routes::concurrent_proofs_match_their_sequential_proofs();
}
