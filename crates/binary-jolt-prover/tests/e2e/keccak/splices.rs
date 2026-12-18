use binary_jolt_arith::records::KeccakRecord;
use binary_jolt_isa::PortCycle;
use binary_jolt_prover::error::{BinaryJoltProverError, PrecompileReplayError, PrecompileStream};
use binary_jolt_verifier::program::ProgramMode;

use super::{check, fixture, Prepared, XKECCAK};
use crate::asm;

#[path = "../../support/keccak/adversarial.rs"]
mod guests;

fn prepare(mode: ProgramMode, seed: i32, conflicting_store: bool) -> Prepared {
    fixture::prepare(
        &guests::guest(seed, conflicting_store),
        XKECCAK,
        mode,
        &[],
        None,
    )
}

fn assert_wrong_prestate(
    prepared: &Prepared,
    calls: &[PortCycle],
    call: usize,
    port: usize,
    case: &str,
) {
    let error = prepared.replay_ports(calls).err().unwrap();
    assert!(
        matches!(
            &error,
            BinaryJoltProverError::RamPortPreValue { cycle, id, .. }
                if *cycle == calls[call].cycle && id.port == port
        ),
        "{case}: {error:?}"
    );
}

fn check_record_splices(mode: ProgramMode) {
    let mut prepared = prepare(mode, 7, false);
    let calls = prepared.ports.clone();
    let records = prepared.port_records();
    assert_eq!(records.len(), 2);
    assert!(records[0].cycle < records[1].cycle);
    assert_eq!(
        KeccakRecord::complete(records[0].s12)[..4],
        calls[1].ports[0].pre_words
    );
    assert_ne!(calls[0].ports[0].pre_words, calls[1].ports[0].pre_words);
    let proof = prepared.prove().unwrap();
    check(&prepared, &proof).unwrap();

    let mut shifted = calls.clone();
    shifted[1].cycle += 1;
    let shifted_witness = prepared.replay_ports(&shifted).unwrap();

    let mut base = calls.clone();
    base[0].ports[0].first_address = calls[0].ports[1].first_address;
    assert_wrong_prestate(&prepared, &base, 0, 0, "A pointer redirected to B");

    let mut offset = calls.clone();
    offset[0].ports[1].first_address += 8;
    assert_wrong_prestate(&prepared, &offset, 0, 1, "B pointer shifted by one word");

    let foreign = prepare(mode, 19, false);
    let mut spliced = calls.clone();
    guests::replace_prestate(&mut spliced[0], &foreign.ports[0]);
    assert_wrong_prestate(
        &prepared,
        &spliced,
        0,
        0,
        "cross-execution input and output splice",
    );

    let mut postwrite = calls.clone();
    guests::replace_prestate(&mut postwrite[0], &calls[1]);
    assert_wrong_prestate(
        &prepared,
        &postwrite,
        0,
        0,
        "aliased input sampled after its write",
    );

    let conflict = prepare(mode, 7, true);
    let mut stale = conflict.ports.clone();
    assert_eq!(stale[1].ports[0].pre_words[0], 29);
    assert_ne!(
        stale[1].ports[0].pre_words[0],
        stale[0].ports[0].pre_words[0]
    );
    let earlier = stale[0].clone();
    guests::replace_prestate(&mut stale[1], &earlier);
    assert_wrong_prestate(
        &conflict,
        &stale,
        1,
        0,
        "stale load across a conflicting store",
    );

    prepared.witness = shifted_witness;
    assert!(matches!(
        prepared.prove(),
        Err(BinaryJoltProverError::PrecompileReplay(PrecompileReplayError::Row {
            stream: PrecompileStream::KeccakCall,
            cycle,
        })) if cycle == calls[1].cycle
    ));
}

// keep: (e) redirected, shifted, spliced, aliased and stale port records are refused in both modes
#[test]
fn adversarial_record_splices_are_refused() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        check_record_splices(mode);
    }
}
