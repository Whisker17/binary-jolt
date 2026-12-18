//! The transcript of each role against an independent inventory of its endpoints.
use binary_jolt_transcript::{inspect_prover_lane, StockKeccakInspection, LANE_RATE_BYTES};
use binary_jolt_verifier::{
    test_utils::{
        snapshot_inventory::snapshot_inventory,
        transcript_inventory::{MixedPhaseInventory, SnapshotFace},
    },
    transcript::RecordedTranscript,
    verifier::replay_chunk_bytes,
    whir::params::DEFAULT_SET_ID,
};
use jolt_transcript::TranscriptEvent;

use super::*;

type Event = TranscriptEvent<F128>;
fn tag(label: &[u8]) -> Vec<u8> {
    let mut bytes = label.to_vec();
    bytes.resize(32, 0);
    bytes
}
fn word(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend(value.to_le_bytes());
}
fn fields(values: &[F128]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| v.to_raw().to_le_bytes())
        .collect()
}
/// A snapshot's root, then its samples `y_1, y_2` when it has them.
fn snapshot(bytes: &mut Vec<u8>, snapshot: &SnapshotIdentity) {
    bytes.extend(snapshot.root());
    if let Some(samples) = snapshot.samples() {
        bytes.extend(fields(&samples));
    }
}

// keep: (c) Chunk replay pins endpoint windows, the merged value phase and the seal
#[test]
fn every_role_has_an_independent_endpoint_request_and_seal_inventory() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        inventory_for_mode(mode);
    }
}

fn inventory_for_mode(mode: ProgramMode) {
    let e = rv64i(mode);
    let p = &e.preprocessing;
    let prepared = cut(p, &e.statement, LOG_10, &e.facts, None).unwrap();
    for chunk in &prepared.chunks {
        let (proof, logs) =
            wire_log::capture(|| prove(p, &chunk.statement, &chunk.witness, backend()).unwrap());
        let snapshot_values = snapshots(&proof, &logs[0]);
        let header = inspect(&proof, p, &chunk.statement).unwrap();
        let recorded: RecordedTranscript = replay_chunk_bytes(VerifyRequest::chunk_bytes(
            p.verifier(),
            &chunk.statement,
            &proof,
            Chunk::default(),
        ))
        .unwrap();
        let device = &chunk.statement.device;
        let m = &device.memory_layout;
        let mut bytes = Vec::new();
        for value in [
            10,
            p.bytecode().log_K() as u64,
            u64::from(header.log_K_ram()),
            m.get_lowest_address(),
            chunk.statement.continuation.as_ref().unwrap().pc_in(),
            m.program_size,
            m.max_trusted_advice_size,
            m.trusted_advice_start,
            m.trusted_advice_end,
            m.max_untrusted_advice_size,
            m.untrusted_advice_start,
            m.untrusted_advice_end,
            m.max_input_size,
            m.max_output_size,
            m.input_start,
            m.input_end,
            m.output_start,
            m.output_end,
            m.stack_size,
            m.stack_end,
            m.heap_size,
            m.heap_end,
            m.io_end,
        ] {
            word(&mut bytes, value);
        }
        for values in [&device.inputs, &device.outputs] {
            word(&mut bytes, values.len() as u64);
            let mut padded = values.clone();
            padded.resize(values.len().next_multiple_of(8), 0);
            bytes.extend(padded);
        }
        word(&mut bytes, u64::from(device.panic));
        bytes.extend(match p.verifier().program() {
            Program::Public(program) => program.digest(),
            Program::Committed(key) => key.digest(),
        });
        word(&mut bytes, header.final_pc());
        bytes.extend(tag(b"binary-jolt/continuation/v1"));
        let block = chunk.statement.continuation.as_ref().unwrap();
        match block {
            Continuation::First {
                t_c,
                pc_out,
                r_out,
                snapshot_out,
                ..
            } => {
                word(&mut bytes, 1);
                word(&mut bytes, 0);
                word(&mut bytes, *t_c);
                word(&mut bytes, *pc_out);
                for r in r_out {
                    word(&mut bytes, *r);
                }
                snapshot(&mut bytes, snapshot_out);
                word(&mut bytes, u64::from(snapshot_out.n()));
            }
            Continuation::Middle {
                c,
                t_c,
                pc_out,
                r_in,
                r_out,
                snapshot_in,
                snapshot_out,
                ..
            } => {
                word(&mut bytes, 2);
                word(&mut bytes, u64::from(*c));
                word(&mut bytes, *t_c);
                word(&mut bytes, *pc_out);
                for r in r_in.iter().chain(r_out) {
                    word(&mut bytes, *r);
                }
                snapshot(&mut bytes, snapshot_in);
                snapshot(&mut bytes, snapshot_out);
                word(&mut bytes, u64::from(snapshot_in.n()));
                word(&mut bytes, u64::from(snapshot_out.n()));
            }
            Continuation::Last {
                c,
                r_in,
                snapshot_in,
                ..
            } => {
                word(&mut bytes, 3);
                word(&mut bytes, u64::from(*c));
                for r in r_in {
                    word(&mut bytes, *r);
                }
                snapshot(&mut bytes, snapshot_in);
                word(&mut bytes, u64::from(snapshot_in.n()));
            }
        }
        bytes.extend(p.descriptor_digest().unwrap().0);
        word(&mut bytes, 0);
        // Compare the entire initialized native state before any logged draw.
        let mut expected = StockKeccakInspection::new(
            &Identity::new(Configuration::RV64I, mode, DEFAULT_SET_ID).session_id(false),
        );
        expected.absorb(&bytes);
        assert_eq!(
            expected.inspect(),
            inspect_prover_lane(&recorded.inner_at(0))
        );
        if mode == ProgramMode::Committed {
            let genesis = !block.has_input();
            assert_eq!(
                recorded
                    .draws()
                    .iter()
                    .filter(|draw| draw.caller.file().ends_with("/src/transcript.rs")
                        && draw.fields == 8)
                    .count(),
                1 + usize::from(genesis)
            );
        }
        let mut positions = Vec::new();
        let mut column_draws = 0;
        let mut draws = recorded
            .draws()
            .iter()
            .filter(|draw| draw.caller.file().ends_with("/src/continuation.rs"));
        for columns in [
            snapshot_values.c_in.as_ref(),
            snapshot_values.c_out.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            let draw = draws.next().unwrap();
            let at = draw.event - 1;
            positions.push(at);
            assert_eq!(
                recorded.events()[at],
                Event::Absorb(fields(columns.as_ref()))
            );
            assert_eq!(draw.fields, 8);
            column_draws += draw.fields;
        }
        assert!(positions.windows(2).all(|p| p[0] < p[1]));
        let seal = draws.next().unwrap().event;
        assert!(draws.next().is_none());
        let tail = &recorded.events()[seal..];
        assert!(tail
            .iter()
            .all(|event| matches!(event, Event::Challenges(_))));
        let seal_draws = tail
            .iter()
            .map(|event| {
                if let Event::Challenges(v) = event {
                    v.len()
                } else {
                    0
                }
            })
            .sum::<usize>();
        assert_eq!(seal_draws, 2);
        let role = block.role();
        let n = block.snapshot_out().or(block.snapshot_in()).unwrap().n();
        let counts = snapshot_inventory(role, usize::from(n) - 2).unwrap().chunk;
        assert_eq!(16 * column_draws, counts.column_squeeze_bytes);
        assert_eq!(16 * seal_draws, counts.seal_squeeze_bytes);
        if role == Role::First {
            let checked = CheckedInputs::of_statement(
                p.verifier(),
                &chunk.statement,
                header.log_T(),
                header.log_K_ram(),
                header.final_pc(),
            )
            .unwrap();
            let inventory =
                MixedPhaseInventory::from_recorded(&recorded, &checked, &proof).unwrap();
            let [(SnapshotFace::Output, phase)] = inventory.snapshots.as_slice() else {
                panic!("First has one snapshot phase");
            };
            // The outgoing point shares a squeeze with two RAM, two register
            // and two batch coefficients.
            assert_eq!(phase.field_draws, column_draws + 6);
            assert_eq!(phase.squeeze_bytes, 224);
            assert_eq!(phase.squeeze_bytes.div_ceil(LANE_RATE_BYTES), 2);
        }
        let open = recorded
            .draws()
            .iter()
            .find(|draw| draw.caller.file().ends_with("verifier/openings.rs") && draw.fields == 8)
            .unwrap()
            .event;
        assert!(positions.iter().all(|at| *at < open));
        assert!(open < seal);
        assert!(recorded.events()[..seal]
            .iter()
            .any(|event| matches!(event, Event::Squeeze(_))));
        assert!(recorded.events()[open..seal]
            .iter()
            .any(|event| matches!(event, Event::Absorb(_))));
    }
}
