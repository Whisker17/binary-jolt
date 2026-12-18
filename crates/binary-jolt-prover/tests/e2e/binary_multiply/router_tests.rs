use super::*;
use binary_jolt_verifier::points::{eq_index, WordLift};

// keep: (d) both binary gathers authenticate the increment at the same cycle point
#[test]
fn mixed_family_router_gathers_the_same_increment() {
    let binary = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    for configuration in [binary, binary.with(Addon::M)] {
        for mode in MODES {
            if configuration.m() {
                mixed_case::<WhirBits>(configuration, mode);
            } else {
                mixed_case::<TransparentBits>(configuration, mode);
            }
        }
    }
}

fn mixed_case<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>>(
    configuration: Configuration,
    mode: ProgramMode,
) {
    let prepared = prepare::<S>(configuration, mode);
    let (mut proof, items) = wire::capture(|| prove(&prepared));
    execution(&prepared, &proof).unwrap();
    let checked = checked(&prepared, &proof);
    let header = header(&prepared, &proof);
    let mut router = binary_jolt_verifier::verifier::read_router::<_, RecordedTranscript>(
        &checked,
        &header,
        None,
        &[],
    )
    .unwrap();
    let cycle = router.read_cycles(&checked).unwrap();
    let cells = cutover::gather_cells(&items, &cycle, configuration);
    assert_eq!(cells.len(), 19);
    assert!(cycle.output.reflected.is_some());
    assert_eq!(
        checked.families().integer_placement().is_some(),
        configuration.m()
    );
    let lift = WordLift::new(&router.slots.x[..6]).unwrap();
    drop(router);
    let inc: F128 = prepared
        .witness
        .bits()
        .iter()
        .take(prepared.witness.cycle_count())
        .enumerate()
        .map(|(j, row)| {
            eq_index(cycle.output.r_3(), j).unwrap()
                * lift.evaluate(prepared.witness.layout().inc(row))
        })
        .sum();
    for at in [cells[9], cells[18]] {
        assert_eq!(wire::values(&proof, at..at + 16), [inc]);
        proof[at] ^= 1;
        assert!(execution(&prepared, &proof).is_err());
        proof[at] ^= 1;
    }
}
