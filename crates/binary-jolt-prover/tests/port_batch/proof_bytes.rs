use crate::key::{stacked, Key};
use crate::stage::{ported, Kind};
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::transcript::recorded_fixture;

// keep: (a) Keccak and MULMOD also prove and verify as standalone port families
#[test]
fn keccak_and_mulmod_prove_and_verify_as_standalone_port_families() {
    let key = Key::new(Configuration::RV64I, ProgramMode::Committed);
    let kinds = [
        Kind::Keccak { records: 3 },
        Kind::Mulmod {
            records: 2,
            live: 3,
        },
    ];
    for kind in kinds {
        let ported = ported(&key, &[kind], true, |families| {
            families.iter().map(|family| stacked(family, 6)).collect()
        });
        let (batch, claims) = ported.prove(&mut recorded_fixture(b"rf-ports")).unwrap();
        let verified = ported.verify(&batch, &mut recorded_fixture(b"rf-ports"));
        assert_eq!(verified.unwrap(), claims, "{kind:?}");
    }
}
