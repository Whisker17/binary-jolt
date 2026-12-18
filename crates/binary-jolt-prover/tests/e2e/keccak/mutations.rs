use binary_jolt_arith::KeccakCall;
use binary_jolt_keccak::{event_schedule, Action, Phase, Shape};
use binary_jolt_prover::error::{BinaryJoltProverError, FactField};
use binary_jolt_verifier::{
    error::{BinaryJoltVerifierError, ProofDecodeError},
    program::ProgramMode,
    proof::{inspect, inspect_checked},
    stages::link::{binary::descriptor::KeccakRecordShape, keccak_port::link::LinkOutput},
};
use jolt_verifier::VerifierError;

use super::{
    check, compiled, first_record, hash::CASES, messages, native_batch, regrind, stream_roundtrip,
    vectors, Prepared,
};
use crate::wire;

// keep: (e) A missing lane, native field, grind or record fails at its actual stream read.
#[test]
fn keccak_wire_inventory_rejects_each_missing_or_malformed_target_with_proof_shape() {
    let prepared = compiled(ProgramMode::Committed);
    let (proof, items) = wire::capture(|| prepared.prove().unwrap());
    let key = prepared.preprocessing.verifier();
    let reads = stream_roundtrip(&proof, key, &prepared.statement);
    let lanes = wire::ranges(&items, "keccak.output_lanes", "fields")
        .next()
        .unwrap();
    let first = messages(&items).next().unwrap();
    let nonce = wire::ranges(&items, "grind", "nonce").next().unwrap();
    let record = first_record(&proof, &items, key, &prepared.statement);
    for (at, cut) in [
        (lanes.start, lanes.start),
        (first, first + 15),
        (nonce.start, nonce.end - 1),
        (record[0], record.last().unwrap() + 15),
    ] {
        let result = check(&prepared, &proof[..cut]);
        assert!(
            matches!(result,Err(BinaryJoltVerifierError::Wire{at:actual,error:ProofDecodeError::Truncated}) if actual==at),
            "{at}: {result:?}"
        );
    }
    let mut trailing = proof.clone();
    trailing.push(0);
    let header = inspect(&proof, key, &prepared.statement).unwrap();
    assert_eq!(header.byte_bound(), proof.len() as u64);
    assert!(matches!(
        check(&prepared, &trailing),
        Err(BinaryJoltVerifierError::Wire {
            at: 0,
            error: ProofDecodeError::Length
        })
    ));
    assert!(
        matches!(reads.replay(&trailing, || Ok(header.body_offset())), Err(BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::TrailingBytes }) if at == proof.len())
    );
    let bits = reads
        .nonce_offsets()
        .find(|(at, _)| *at == nonce.start)
        .unwrap()
        .1;
    let mut bad = proof;
    bad[nonce.clone()].copy_from_slice(&bits.nonce_bound().to_le_bytes());
    assert!(
        matches!(check(&prepared, &bad),Err(BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::ProofShape}) if at==nonce.start)
    );
}

// keep: (e) the prover refuses an execution whose port records were dropped
#[test]
fn omitted_adapter_records_are_rejected_before_the_first_proving_round() {
    let prepared = compiled(ProgramMode::Committed);
    assert_eq!(prepared.port_records().len(), 4);
    assert!(matches!(
        prepared.replay_ports(&[]),
        Err(BinaryJoltProverError::FactMismatch {
            field: FactField::RamPreValue,
            ..
        })
    ));
}

// On a full table the early padding term (1 + used)·G vanishes.
// The cycle reduction still binds the claimed value of G.
fn full_table_batch(output: LinkOutput) -> &'static str {
    match output {
        LinkOutput::Padding(_) => "reduce.cycles",
        LinkOutput::Flag(_) | LinkOutput::Cycle(_) | LinkOutput::Mirror(_) => "memory.bytecode",
    }
}

// keep: (e) each transmitted Keccak cell fails in production and, after regrinding, at its own relation
#[test]
fn every_keccak_wire_scalar_reaches_its_exact_outer_relation() {
    #[derive(Debug)]
    enum Mutation {
        Trace(usize),
        Address,
        Record(usize),
        OutputLane(usize),
        NativeMessage { index: usize, phase: Phase },
        Split(usize),
        SplitPair,
    }
    enum Expected {
        Batch(&'static str),
        Relation {
            batch: &'static str,
            stage: &'static str,
            reason: &'static str,
        },
        Terminal(&'static str),
    }
    impl Expected {
        fn accepts(&self, error: &BinaryJoltVerifierError) -> bool {
            match (self, error) {
                (Self::Batch(wanted), BinaryJoltVerifierError::Batch { batch, .. }) => {
                    batch == wanted
                }
                (Self::Terminal(wanted), BinaryJoltVerifierError::Batch { batch, source }) => {
                    batch == wanted
                        && matches!(source.as_ref(), BinaryJoltVerifierError::TerminalMismatch { batch } if batch == wanted)
                }
                (
                    Self::Relation {
                        batch: wanted,
                        stage: expected_stage,
                        reason: expected_reason,
                    },
                    BinaryJoltVerifierError::Batch { batch, source },
                ) => {
                    *batch == *wanted
                        && matches!(source.as_ref(), BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed { stage, reason }) if stage.as_str() == *expected_stage && reason.as_str() == *expected_reason)
                }
                _ => false,
            }
        }
    }

    let prepared = compiled(ProgramMode::Committed);
    let (proof, items) = wire::capture(|| prepared.prove().unwrap());
    check(&prepared, &proof).unwrap();
    regrind(&prepared, &proof).unwrap();
    let checked = inspect_checked(
        &proof,
        prepared.preprocessing.verifier(),
        &prepared.statement,
    )
    .unwrap();
    let shape = checked.chains().unwrap().keccak_shape().unwrap();
    let record = first_record(
        &proof,
        &items,
        prepared.preprocessing.verifier(),
        &prepared.statement,
    );
    let messages = messages(&items).collect::<Vec<_>>();
    let links = wire::ranges(&items, "router.cycles", "input").collect::<Vec<_>>();
    let values = wire::ranges(&items, "router.cycles", "output").collect::<Vec<_>>();
    let split = wire::ranges(&items, "keccak.split", "fields").collect::<Vec<_>>();
    let lanes = wire::ranges(&items, "keccak.output_lanes", "fields")
        .next()
        .unwrap();
    let address = wire::ranges(&items, "keccak.records", "address")
        .next()
        .unwrap()
        .start;
    let wrapper = |reason| Expected::Relation {
        batch: "prepare_hosts",
        stage: "reduce.families:Keccak",
        reason,
    };
    let mut cases = Vec::new();
    for field in 0..6 {
        cases.push((Mutation::Trace(field), Expected::Batch("router.cycles")));
    }
    cases.push((Mutation::Address, Expected::Batch("memory.bytecode")));
    let outputs = checked.families().keccak_ports()[0].shape.link_outputs();
    for (index, output) in outputs.into_iter().enumerate() {
        cases.push((
            Mutation::Record(index),
            Expected::Terminal(full_table_batch(output)),
        ));
    }
    for index in 0..25 {
        cases.push((
            Mutation::OutputLane(index),
            wrapper("Keccak wrapper: Verify(KeccakProduct)"),
        ));
    }
    let mut index = 0;
    for event in event_schedule(shape).unwrap() {
        if let Action::Observe { message } = event.action {
            let reason = match event.phase {
                Phase::NativeLabel | Phase::NativeShape | Phase::OutputLanes => continue,
                Phase::FirstScalar => Some("Keccak wrapper: Verify(KeccakProduct)"),
                Phase::Product { .. } if message == 0 => {
                    Some("Keccak wrapper: Verify(KeccakProduct)")
                }
                Phase::PackSegment { layer: 0, round: 0 }
                | Phase::Position { layer: 0, round: 0 }
                | Phase::Terminal { layer: 0 }
                    if message == 0 =>
                {
                    Some("Keccak wrapper: Verify(KeccakLayer)")
                }
                Phase::MiddleRound { round: 0 } | Phase::MiddleWord if message == 0 => {
                    Some("Keccak wrapper: Verify(KeccakMiddleOpening)")
                }
                Phase::InputPack { round: 0 } | Phase::InputSlot { round: 0 } | Phase::Slices
                    if message == 0 =>
                {
                    Some("Keccak wrapper: Verify(KeccakInputOpening)")
                }
                _ => None,
            };
            if let Some(reason) = reason {
                cases.push((
                    Mutation::NativeMessage {
                        index,
                        phase: event.phase,
                    },
                    wrapper(reason),
                ));
            }
            index += 1;
        }
    }
    assert_eq!(index, messages.len());
    for index in 0..4 {
        cases.push((Mutation::Split(index), wrapper("Keccak boundary split")));
    }
    cases.push((Mutation::SplitPair, wrapper("Keccak boundary split")));
    let mut failures = Vec::new();
    for (mutation, expected) in cases {
        let label = match &mutation {
            Mutation::NativeMessage { index, phase } => format!("{phase:?} message {index}"),
            other => format!("{other:?}"),
        };
        let mut bad = proof.clone();
        // RV64I with Xkeccak has 18 native outputs and the advice claim at index ten.
        // The first two-flavour link sends both weights, Inc, then the count.
        let at = match mutation {
            Mutation::Trace(field) => match field {
                0 => links[0].start,
                1..=2 => values[18 + field].start,
                3 => values[22].start,
                4 => values[21].start,
                5 => values[10].start,
                _ => unreachable!(),
            },
            Mutation::Address => address,
            Mutation::Record(i) => record[i],
            Mutation::OutputLane(i) => lanes.start + 16 * i,
            Mutation::NativeMessage { index, .. } => messages[index],
            Mutation::Split(i) => split[i].start,
            Mutation::SplitPair => {
                bad[split[1].start] ^= 1;
                split[0].start
            }
        };
        bad[at] ^= 1;
        if check(&prepared, &bad).is_ok() {
            failures.push(format!("{label}: production verifier accepted"));
        }
        // Regrinding exercises the actual algebraic failure even if the mutation
        // changes an earlier nonce's transcript prefix.
        match regrind(&prepared, &bad) {
            Err(error) if expected.accepts(&error) => {}
            Err(error) => failures.push(format!("{label}: unexpected exact rejection {error:?}")),
            Ok(()) => failures.push(format!("{label}: algebraic replay accepted")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The host batch `batch` rejects at its terminal check.
fn terminal_mismatch(error: &BinaryJoltVerifierError, batch: &str) -> bool {
    matches!(error, BinaryJoltVerifierError::Batch { batch: actual, source }
        if *actual == batch
            && matches!(source.as_ref(), BinaryJoltVerifierError::TerminalMismatch { batch: rejected }
                if *rejected == batch))
}

fn exact_relation(error: &BinaryJoltVerifierError, batch: &str, stage: &str, reason: &str) -> bool {
    matches!(error,BinaryJoltVerifierError::Batch{batch:actual,source} if *actual==batch&&matches!(source.as_ref(),BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed{stage:actual_stage,reason:actual_reason}) if actual_stage==stage && actual_reason==reason))
}

// keep: (e) every flavour binds all 25 output lanes before the native segment challenges
#[test]
fn every_published_output_lane_is_bound_before_native_segment_challenges() {
    for flavour in KeccakCall::ALL {
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let prepared = vectors::prepare(flavour, mode);
            let (proof, items) = wire::capture(|| prepared.prove().unwrap());
            let start = wire::ranges(&items, "keccak.output_lanes", "fields")
                .next()
                .unwrap()
                .start;
            regrind(&prepared, &proof).unwrap();
            for lane in 0..25 {
                let mut bad = proof.clone();
                bad[start + 16 * lane] ^= 1;
                let error = regrind(&prepared, &bad).unwrap_err();
                assert!(
                    exact_relation(
                        &error,
                        "prepare_hosts",
                        "reduce.families:Keccak",
                        "Keccak wrapper: Verify(KeccakProduct)"
                    ),
                    "{flavour:?} {mode:?} lane {lane}: {error:?}"
                );
            }
        }
    }
}

fn assert_keccak_link_rejection(prepared: &Prepared, proof: &[u8], offsets: &[usize]) {
    let key = prepared.preprocessing.verifier();
    let checked = inspect_checked(proof, key, &prepared.statement).unwrap();
    let outputs = checked.families().keccak_ports()[0].shape.link_outputs();
    for (index, &offset) in offsets.iter().enumerate() {
        let mut bad = proof.to_vec();
        bad[offset] ^= 1;
        let error = regrind(prepared, &bad).unwrap_err();
        assert!(
            terminal_mismatch(&error, full_table_batch(outputs[index])),
            "early record output {index}: {error:?}"
        );
    }
}

// keep: (e) the five-member link authenticates flags and each cycle-pointer read
#[test]
fn all_keccak_record_endpoints_are_authenticated() {
    let prepared = vectors::prepare(KeccakCall::KeccakF, ProgramMode::Committed);
    let (proof, items) = wire::capture(|| prepared.prove().unwrap());
    let offsets = first_record(
        &proof,
        &items,
        prepared.preprocessing.verifier(),
        &prepared.statement,
    );
    assert_keccak_link_rejection(&prepared, &proof, &offsets);
}

// keep: (e) the node domain word and the leaf sponge chain are bound to the native checkpoints
#[test]
fn compiled_node_domain_and_leaf_sponge_chain_are_bound_to_native_checkpoints() {
    for selector in [0, 2] {
        let case = CASES[selector];
        let prepared = case.prepare(ProgramMode::Committed);
        case.assert_execution(&prepared);
        let (mut bad, items) = wire::capture(|| prepared.prove().unwrap());
        let header = inspect(&bad, prepared.preprocessing.verifier(), &prepared.statement).unwrap();
        let batch = native_batch(header.exponents());
        let shape = Shape::new(usize::from(batch.n()), KeccakRecordShape::GKR_DEPTH).unwrap();
        let schedule = event_schedule(shape).unwrap();
        let index = schedule
            .into_iter()
            .filter(|event| {
                matches!(event.action, Action::Observe { .. })
                    && !matches!(event.phase, Phase::NativeShape | Phase::OutputLanes)
            })
            .position(|event| event.phase == Phase::MiddleWord)
            .unwrap();
        bad[messages(&items).nth(index).unwrap()] ^= 1;
        let error = regrind(&prepared, &bad).unwrap_err();
        assert!(
            matches!(&error, BinaryJoltVerifierError::Batch { batch: "prepare_hosts", source }
                if matches!(source.as_ref(), BinaryJoltVerifierError::Verifier(
                    VerifierError::StageClaimSumcheckFailed { stage, reason }
                ) if stage == "reduce.families:Keccak" && reason == "Keccak wrapper: Verify(KeccakMiddleOpening)")),
            "case {selector}, message {index}: {error:?}"
        );
    }
}
