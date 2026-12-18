//! Soundness rejections: a prover's changed records or trace, or a changed
//! bound value, fail batch `reduce.ports` or the closing of
//! a straddle field against the committed records; an execution's protected
//! writes fail the RAM batches.

use super::harness::{key, key_of, Advice, Fixture};
use super::ram::Ram;
use super::scenario::{increments, Scenario};
use crate::asm;
use crate::fixture::guest_words;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::Configuration;
use binary_jolt_prover::stages::link::ports::{straddle_record, PortRecord};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::reduce::ports::WordSource;
use jolt_field::{One, F128};

const LOAD: usize = 0;
const STORE: usize = 1;

/// The verdict on `scenario`'s records changed by `change` over the
/// scenario's own execution: a false `reduce.ports` relation, or the
/// verifier's rejection of the proof.
fn committed(
    scenario: &Scenario,
    protected: bool,
    change: impl FnOnce(&mut Vec<Vec<PortRecord>>),
) -> Result<(), String> {
    let key = key(ProgramMode::Committed);
    let fixture = Fixture::new(&key, &[], scenario, protected)?;
    let mut records = fixture.records();
    change(&mut records);
    fixture
        .prove(records)
        .and_then(|proven| fixture.verify(&proven))
}

/// The verdict on an execution whose RAM accesses and committed records are
/// both `scenario`'s records changed by `change`, beside the scenario's trace.
fn executed(
    scenario: &Scenario,
    change: impl FnOnce(&mut Vec<Vec<PortRecord>>),
) -> Result<(), String> {
    let mut scenario = scenario.clone();
    let mut records: Vec<_> = (scenario.records.iter())
        .map(|records| records.clone().unwrap_or_default())
        .collect();
    change(&mut records);
    for (slot, changed) in scenario.records.iter_mut().zip(records) {
        if let Some(slot) = slot {
            *slot = changed;
        }
    }
    committed(&scenario, false, |_| {})
}

fn scenario() -> Scenario {
    Scenario::new(&key(ProgramMode::Committed), [true, true])
}

// keep: (e) the read sum-check binds the memory share from the virtual word rounds
#[test]
fn a_changed_virtual_port_read_target_rejects() {
    let key = key(ProgramMode::Committed);
    let mut fixture = Fixture::new(&key, &[], &scenario(), false).unwrap();
    let proven = fixture.prove(fixture.records()).unwrap();
    fixture.ram.tamper_memory_target();
    assert!(fixture.verify(&proven).is_err());
}

// keep: (e) a changed read share at r_4 rejects
#[test]
fn a_changed_read_share_rejects() {
    let key = key(ProgramMode::Committed);
    let fixture = Fixture::new(&key, &[], &scenario(), false).unwrap();
    let proven = fixture.prove(fixture.records()).unwrap();
    assert!(fixture
        .verify_with(&proven, |family, bound| if family == STORE {
            bound.access += F128::one();
        })
        .is_err());
}

// keep: (e) a changed StraddleStore protection share at r_4 rejects
#[test]
fn a_changed_store_protection_share_at_r4_rejects() {
    let key = key(ProgramMode::Committed);
    let fixture = Fixture::new(&key, &[], &scenario(), true).unwrap();
    let proven = fixture.prove(fixture.records()).unwrap();
    let result = fixture.verify_with(&proven, |family, bound| {
        if family == STORE {
            bound.protected = bound.protected.map(|share| share + F128::one());
        }
    });
    assert!(result.is_err());
}

// keep: (e) a changed StraddleStore value share at r_5 rejects
#[test]
fn a_changed_store_value_share_at_r5_rejects() {
    let key = key(ProgramMode::Committed);
    let fixture = Fixture::new(&key, &[], &scenario(), false).unwrap();
    let proven = fixture.prove(fixture.records()).unwrap();
    let result = fixture.verify_with(&proven, |family, bound| {
        if family == STORE {
            bound.written = bound.written.map(|share| share + F128::one());
        }
    });
    assert!(result.is_err());
}

// keep: (e) omitting a straddle's record fails coverage
#[test]
fn a_missing_record_rejects() {
    assert!(executed(&scenario(), |records| {
        let _missing = records[STORE].remove(2);
    })
    .is_err());
}

// keep: (e) a record at a cycle that does not straddle fails coverage and the link
#[test]
fn an_extra_record_rejects() {
    let scenario = scenario();
    let old = scenario.old(28);
    assert!(executed(&scenario, |records| {
        records[LOAD].push(straddle_record(Family::StraddleLoad, 2, 12, 28, old, 0));
    })
    .is_err());
}

// keep: (e) a record's kind, offset or base disagreeing with its cycle fails the link
#[test]
fn a_changed_kind_offset_or_base_rejects() {
    // Load record 1 is LW at offset 7 (pair 4), cycle 3, word 3.
    let scenario = scenario();
    let changes: [(usize, usize); 3] = [(7, 3), (3, 3), (4, 4)];
    for (pair, base) in changes {
        let old = scenario.old(base);
        let result = executed(&scenario, |records| {
            records[LOAD][1] = straddle_record(Family::StraddleLoad, pair, 3, base, old, 0);
        });
        assert!(result.is_err(), "pair {pair} at word {base}");
    }
}

// keep: (e) a bit outside the store mask fails the committed increment opening
#[test]
fn a_mask_violation_rejects() {
    let error = executed(&scenario(), |records| {
        // Store record 0 is SH at offset 7: lane 0 holds only bits 56–63.
        let [(WordSource::Delta(0), delta)] = records[STORE][0].words.as_mut_slice() else {
            panic!("expected one store increment segment")
        };
        delta[0] ^= 1;
    })
    .unwrap_err();
    // The value check opens the committed increments against the expected ones.
    assert!(
        error.starts_with(
            "reduce.cycles on the port claims: \
             Verifier(StageClaimSumcheckFailed { stage: \"reduce.cycles\""
        ),
        "{error}"
    );
}

// keep: (e) zero pointers and unchanged RAM cannot hide a nonzero unused store increment
#[test]
fn an_unused_straddle_store_increment_rejects() {
    let key = key(ProgramMode::Committed);
    let fixture = Fixture::new(&key, &[], &scenario(), false).unwrap();
    let mut proven = fixture.prove(fixture.records()).unwrap();
    fixture.verify(&proven).unwrap();
    for lanes in [[1, 0], [0, 1]] {
        proven.records[STORE].push(PortRecord {
            flavour: None,
            cycle: 0,
            bases: vec![0],
            words: vec![(WordSource::Delta(0), lanes.into())],
        });
        let error = fixture.verify(&proven).unwrap_err();
        assert!(
            error.starts_with("reduce.cycles on the port claims:"),
            "{lanes:?}: {error}"
        );
        let _ = proven.records[STORE].pop().unwrap();
    }
}

// keep: (e) share changes that cancel across a Keccak family and a straddle family reject
#[test]
fn a_cancelling_share_change_in_another_family_rejects() {
    let key = key(ProgramMode::Committed);
    let fixture = Fixture::new(&key, &[Advice::Keccak], &scenario(), false).unwrap();
    let proven = fixture.prove(fixture.records()).unwrap();
    assert_eq!(fixture.verify(&proven), Ok(()));
    let shift = F128::from_raw(0x5eed);
    let result = fixture.verify_with(&proven, |family, bound| {
        if family == 0 || family == 1 + STORE {
            bound.access += shift;
        }
    });
    assert!(result.is_err());
}

// keep: (e) an LD and a discarded LOAD8_X0 both require the second word to lie in RAM
#[test]
fn a_straddle_at_word_k_minus_two_proves_and_at_k_minus_one_rejects() {
    let key = key(ProgramMode::Committed);
    let words = 1_usize << key.checked().log_K_ram();
    for pair in [12, 25] {
        for (base, proves) in [(words - 2, true), (words - 1, false)] {
            let mut scenario = Scenario::new(&key, [true, false]);
            scenario.access(Family::StraddleLoad, pair, 11, base, 0);
            let verdict = Fixture::new(&key, &[], &scenario, false).and_then(|fixture| {
                fixture
                    .prove(fixture.records())
                    .and_then(|proven| fixture.verify(&proven))
            });
            assert_eq!(
                verdict.is_ok(),
                proves,
                "pair {pair} at word {base}: {verdict:?}"
            );
        }
    }
}

// keep: (e) a discarded load's old word that differs from the RAM before it rejects
#[test]
fn a_discarded_load_with_an_old_word_off_the_ram_rejects() {
    // Load record 4 is LOAD8_X0 at offset 7 (pair 25): no register holds its words.
    let mut scenario = scenario();
    scenario.origins[LOAD][4].old[0] ^= 1;
    assert!(committed(&scenario, false, |_| {}).is_err());
}

// keep: (e) a public class with zero live records cannot account for an event
#[test]
fn straddle_event_in_a_zero_live_class_rejects() {
    let mut scenario = scenario();
    scenario.zero_live = Some((Family::StraddleLoad, 4));
    assert!(committed(&scenario, false, |_| {}).is_err());
}

// keep: (e) two stores with equal nonzero increments at distinct protected words fail RAM protection
#[test]
fn two_equal_increments_at_distinct_protected_addresses_reject() {
    let mut scenario = scenario();
    let source = 0x0f0f_0f0f_0f0f_0f0f;
    // Words 20–21 and 26–27 are protected and zero before these stores, so
    // without the address point `q` their increments cancel.
    scenario.access(Family::StraddleStore, 4, 8, 20, source);
    scenario.access(Family::StraddleStore, 4, 10, 26, source);
    let stores = scenario.stores();
    assert_eq!(increments(&stores[3]), increments(&stores[4]));
    assert_ne!(increments(&stores[3]), [0, 0]);
    let error = committed(&scenario, true, |_| {}).unwrap_err();
    assert!(error.starts_with("memory."), "{error}");
}

// keep: (e) a committed RAM image claim over another program's static table fails the face check
#[test]
fn committed_ram_image_face_mismatch_rejects() {
    let key = key(ProgramMode::Committed);
    let mut words = guest_words(Configuration::RV64I);
    words[7] = asm::addi(7, 0, 6);
    let other = key_of(ProgramMode::Committed, &words);
    let checked = key.checked();
    // The other program's image differs in one text word; its RAM proof is
    // otherwise honest on that image.
    let ram = Ram::prove(&other, &checked, &[], None).unwrap();
    let error = ram.verify(&checked).err().unwrap();
    assert!(error.starts_with("memory.image face"), "{error}");
}
