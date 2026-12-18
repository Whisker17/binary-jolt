//! The append and squeeze stream of an `rv64i_zicclsm` proof against an independently
//! written schedule, in both program modes.
use super::{family, zicclsm};
use crate::support::{self, Event, Program, RecordedTranscript};
use crate::wire;
use binary_jolt_arith::Configuration;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::prove_with_transcript;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::verifier::{
    read_router, replay_bytes, ByteAdmission, Single, VerifyRequest,
};
use binary_jolt_verifier::whir::WhirBits;
use binary_jolt_verifier::{
    grinding::RoundBatch,
    proof::{inspect, inspect_checked},
};
use jolt_field::{CanonicalBytes, F128};

use std::slice::Iter;

fn expect_field(events: &mut Iter<'_, Event>, value: F128) {
    let mut body = vec![0; 16];
    value.to_bytes_le(&mut body);
    assert_eq!(events.next(), Some(&Event::Absorb(body)));
}
fn expect_fields(events: &mut Iter<'_, Event>, values: &[F128]) {
    let mut body = vec![0; 16 * values.len()];
    for (value, bytes) in values.iter().zip(body.as_chunks_mut::<16>().0) {
        value.to_bytes_le(bytes);
    }
    assert_eq!(events.next(), Some(&Event::Absorb(body)));
}
fn expect_challenges(events: &mut Iter<'_, Event>, count: usize) {
    let mut seen = 0;
    while seen < count {
        let Some(Event::Challenges(values)) = events.next() else {
            panic!("expected a field draw")
        };
        assert_ne!(values.as_slice(), []);
        seen += values.len();
    }
    assert_eq!(seen, count);
}
/// A grinding nonce: one 8-byte word, then the 8-byte proof-of-work squeeze.
fn expect_nonce(events: &mut Iter<'_, Event>) {
    assert!(matches!(events.next(), Some(Event::Absorb(word)) if word.len() == 8));
    assert_eq!(events.next(), Some(&Event::Squeeze(8)));
}

/// The batches of one proof in schedule order, each with its rounds and the wire
/// values absorbed after them.
struct Batch {
    label: &'static str,
    rounds: Vec<Vec<F128>>,
    outputs: Vec<F128>,
}

fn batches(proof: &[u8], items: &[Item], committed: bool) -> Vec<Batch> {
    [
        "spartan.outer",
        "router.slots",
        "router.cycles",
        "memory.read",
        "memory.image",
        "memory.value",
        "memory.bytecode",
        "reduce.cycles",
    ]
    .into_iter()
    .filter(|&label| committed || label != "memory.image")
    .map(|label| Batch {
        label,
        rounds: wire::ranges(items, label, "fields")
            .map(|r| wire::values(proof, r))
            .collect(),
        outputs: wire::outputs(proof, items, label),
    })
    .collect()
}

/// At zero occupancy Zicclsm follows the RV64I schedule. Neither proof sends
/// Inc or straddle coverage values in `router.cycles`.
#[test]
fn configured_transcript_follows_the_prescribed_schedule() {
    for (configuration, dimensions, register_vars, bytecode_scalars, public_ends, committed_ends) in [
        (
            Configuration::RV64I,
            (3, 5),
            5,
            17,
            &[3, 8, 26, 33, 37, 38, 294][..],
            &[3, 8, 26, 33, 289, 293, 550, 806][..],
        ),
        (
            zicclsm(),
            (3, 5),
            5,
            17,
            &[3, 8, 26, 33, 37, 38, 294],
            &[3, 8, 26, 33, 289, 293, 550, 806],
        ),
    ] {
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let (statement, preprocessing, witness) =
                support::program_fixture_under(Program::CountingLoop, 6, mode, configuration);
            let layout = witness.layout();
            let (t, b, a) = (6, layout.log_K_bytecode(), layout.log_K_ram());
            assert_eq!((b, a), dimensions);
            let (d_b, d_a) = (layout.bytecode_ra().len(), layout.ram_ra().len());
            let ((proof, prover), items) = wire::capture(|| {
                prove_with_transcript::<TransparentBits, RecordedTranscript>(
                    &preprocessing,
                    &statement,
                    &witness,
                    &BinaryJoltBackend::optimized(),
                )
                .unwrap()
            });
            let verified = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap();
            assert_eq!(prover.events(), verified.events());
            let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
            let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
            let values = read_router::<_, RecordedTranscript>(&checked, &header, None, &[])
                .unwrap()
                .read_cycles(&checked)
                .unwrap()
                .values;
            assert_eq!(values.exit, None);
            assert_eq!(values.inc, None);
            assert_eq!(values.straddle, None);
            let committed = mode == ProgramMode::Committed;
            let start = verified.grinds().first().unwrap().event;
            let mut events = verified.events()[start..].iter();
            let mut ends = Vec::new();
            let mut absorbed = 0;
            for Batch {
                label: name,
                rounds,
                outputs,
            } in batches(&proof, &items, committed)
            {
                // (tau lengths, challenges, input claims, rounds, stored coefficients)
                let (taus, challenges, inputs, round_count, coefficients): (&[usize], _, _, _, _) =
                    match name {
                        "spartan.outer" => (&[t + 6], 0, 1, t + 6, 3),
                        "router.slots" => (&[], 2, 1, 17, 2),
                        "router.cycles" => (&[], 0, 5, t, 5),
                        "memory.read" => (&[a], 3, 3, t + a.max(register_vars), 3),
                        "memory.image" => (&[], 0, 1, 2, 2),
                        "memory.value" => (&[], 2, 2, t, 4),
                        "memory.bytecode" => (&[], bytecode_scalars, 1, b, 2),
                        // Seven coefficients, then `μ_c` for the `d_b + d_a + 2` chunks; degree
                        // `max(d_b + 1, d_a + 1, 3)` with `ChunkMirror`.
                        "reduce.cycles" => (&[], 9 + d_b + d_a, 4, t, (d_b.max(d_a) + 1).max(3)),
                        _ => unreachable!(),
                    };
                for &len in taus {
                    expect_nonce(&mut events);
                    expect_challenges(&mut events, len);
                }
                for _ in 0..challenges {
                    assert!(
                        matches!(events.next(), Some(Event::Challenges(_))),
                        "{name}"
                    );
                }
                // Every proof draws the RAM protection coefficient γ after the read
                // coefficients.
                if name == "memory.read" {
                    expect_challenges(&mut events, 1);
                }
                if name == "memory.image" {
                    expect_field(
                        &mut events,
                        wire::values(
                            &proof,
                            wire::ranges(&items, "memory.image", "input")
                                .next()
                                .unwrap(),
                        )[0],
                    );
                }
                for _ in 0..inputs {
                    assert!(
                        matches!(events.next(), Some(Event::Challenges(_))),
                        "{name}"
                    );
                }
                assert_eq!(rounds.len(), round_count, "{name}");
                for stored in &rounds {
                    assert_eq!(stored.len(), coefficients, "{name}");
                    expect_fields(&mut events, stored);
                    expect_nonce(&mut events);
                    expect_challenges(&mut events, 1);
                }
                for &value in &outputs {
                    expect_field(&mut events, value);
                }
                absorbed += outputs.len();
                ends.push(absorbed);
                if committed && matches!(name, "memory.image" | "memory.bytecode") {
                    expect_challenges(&mut events, 8);
                }
            }
            expect_challenges(&mut events, 8);
            assert_eq!(events.next(), None);
            let expected = if committed {
                committed_ends
            } else {
                public_ends
            };
            assert_eq!(ends, expected, "{configuration:?} {mode:?}");
        }
    }
}

/// Committed integer proofs retain one image and one bytecode static-column phase.
#[test]
fn integer_static_columns_keep_native_reduction_order() {
    let (statement, preprocessing, witness, _) = family::fixture_with(
        &[family::mul(5, 3, 1), family::div(6, 1, 3)],
        ProgramMode::Committed,
    );
    let ((proof, prover), items) = wire::capture(|| {
        prove_with_transcript::<WhirBits, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let verifier = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert_eq!(
        coalesced_absorptions(prover.events()),
        coalesced_absorptions(verifier.events())
    );
    assert_eq!(prover.state(), verifier.state());
    let columns = prover
        .draws()
        .iter()
        .filter(|draw| draw.caller.file().ends_with("/src/transcript.rs") && draw.fields == 8)
        .map(|draw| draw.event)
        .collect::<Vec<_>>();
    assert_eq!(columns.len(), 2, "image and bytecode static columns");
    let mut events = prover.events()[columns[1]..].iter();
    expect_challenges(&mut events, 8);
    let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
    let integer = checked.prepared_integer().unwrap();
    assert_eq!(
        integer.hosting().members(RoundBatch::Bytecode).count(),
        1,
        "the two records share one pointer certificate"
    );
    let values = wire::outputs(&proof, &items, "memory.bytecode");
    let outputs = &values[257..];
    assert_ne!(outputs.len(), 0);
    let mut hosted_outputs = prover.events()[columns[1] - outputs.len()..columns[1]].iter();
    for &value in outputs {
        expect_field(&mut hosted_outputs, value);
    }
    assert!(integer.plan().is_some());
    assert_eq!(
        header.counts().unwrap().integer_counts.iter().sum::<u64>(),
        2
    );
    let (query, _) = *prover.script().integer_query.get().unwrap();
    let partials: Vec<_> = items
        .iter()
        .filter(|i| i.label == "bitz.partial")
        .flat_map(|i| proof[i.range.clone()].iter().copied())
        .collect();
    assert_ne!(partials, [] as [u8; 0]);
    let encoded = Event::Absorb(partials);
    assert_eq!(
        prover.events()[query..columns[0]]
            .iter()
            .filter(|e| **e == encoded)
            .count(),
        1
    );
    assert!(matches!(events.next(), Some(Event::Challenges(_))));
}

fn coalesced_absorptions(events: &[Event]) -> Vec<Event> {
    let mut result = Vec::new();
    for event in events {
        match (result.last_mut(), event) {
            (Some(Event::Absorb(previous)), Event::Absorb(bytes)) => {
                previous.extend_from_slice(bytes);
            }
            _ => result.push(event.clone()),
        }
    }
    result
}
