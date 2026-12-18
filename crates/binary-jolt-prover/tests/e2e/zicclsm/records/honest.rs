//! Honest straddle executions prove.

use super::harness::{key, Advice, Fixture};
use super::scenario::Scenario;
use binary_jolt_arith::straddle::Family;
use binary_jolt_verifier::program::ProgramMode;
use jolt_field::{Zero, F128};

// keep: (a) every straddle occupancy, including none, proves with and without write protection
#[test]
fn zicclsm_only_keys_prove_in_both_modes_for_every_occupancy() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let key = key(mode);
        for occupancy in [[false, false], [true, false], [false, true], [true, true]] {
            let scenario = Scenario::new(&key, occupancy);
            for protected in [false, true] {
                let fixture = Fixture::new(&key, &[], &scenario, protected).unwrap();
                let proven = fixture.prove(fixture.records()).unwrap();
                assert_eq!(
                    fixture.verify(&proven),
                    Ok(()),
                    "{mode:?}, {occupancy:?}, protected {protected}"
                );
            }
        }
    }
}

// keep: (a) straddle families share the batch with Keccak and MULMOD families
#[test]
fn mixed_key_with_advice_and_port_families_proves() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let key = key(mode);
        let scenario = Scenario::new(&key, [true, true]);
        for protected in [false, true] {
            let fixture = Fixture::new(
                &key,
                &[Advice::Keccak, Advice::Mulmod { live: 3 }],
                &scenario,
                protected,
            )
            .unwrap();
            let proven = fixture.prove(fixture.records()).unwrap();
            assert_eq!(
                fixture.verify(&proven),
                Ok(()),
                "{mode:?}, protected {protected}"
            );
        }
    }
}

// keep: (c) unused zero pointers do not count as extra calls at cycle zero
#[test]
fn cycle_zero_straddle_proves_alone_and_beside_unused_records() {
    let key = key(ProgramMode::Committed);
    for family in Family::ALL {
        let slot = family as usize;
        for bits in [0, 2] {
            let mut scenario = Scenario::new(&key, [false, false]);
            scenario.bits[slot] = bits;
            scenario.records[slot] = Some(Vec::new());
            scenario.access(family, 0, 0, 28, 0xabcd);
            let fixture = Fixture::new(&key, &[], &scenario, false).unwrap();
            let proven = fixture.prove(fixture.records()).unwrap();
            fixture.verify(&proven).unwrap();
        }
    }
}

// keep: (b) a protected store reservation opens zero writes with loads alone or no port events
#[test]
fn reserved_store_without_live_writes_proves() {
    let key = key(ProgramMode::Committed);
    for loads in [true, false] {
        let mut scenario = Scenario::new(&key, [loads, false]);
        scenario.records[Family::StraddleStore as usize] = Some(Vec::new());
        let fixture = Fixture::new(&key, &[], &scenario, true).unwrap();
        let store = &fixture.cases.last().unwrap().bound;
        assert_eq!(store.protected, Some(F128::zero()));
        assert_eq!(store.written, Some(F128::zero()));
        let proven = fixture.prove(fixture.records()).unwrap();
        fixture.verify(&proven).unwrap();
        assert!(fixture
            .verify_with(&proven, |_, bound| {
                bound.protected = bound.protected.map(|_| F128::from_raw(1));
            })
            .is_err());
    }
}
