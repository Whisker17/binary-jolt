use super::chunks::{prove_run, Run};
use super::{genesis::delayed_read, wire::advised_native_start, Traced};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_prover::continuation::ChunkBuilder;
use binary_jolt_prover::prover::wire_log;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::proof::inspect_checked;
use binary_jolt_verifier::{
    admission::descriptor::rows,
    continuation::Role,
    proof::{inspect, stream::ProofReads},
    snapshot::{verify_certificate, SnapshotContext},
    transcript::{with_recorded_init_observer, Identity, RecordedTranscript},
    verifier::{replay_chunk_bytes, verify, Chunk, VerifyRequest},
    whir::params::TERMINAL_CLOSING_BITS,
};
use jolt_transcript::{TranscriptEvent, WORD_BYTES};
use std::cell::Cell;
mod history;
mod physical;

// keep: (c) a supplied port remains queued for witness construction after validation
#[test]
fn validation_preserves_queued_call() {
    let (traced, bytes) = physical::late_keccak_fixture();
    let calls = traced.execution.ports.as_slice();
    assert_eq!(calls.len(), 1);
    let parameters = Default::default();
    let mut builder = ChunkBuilder::new(
        &traced.preprocessing,
        &traced.statement,
        traced.log_t,
        None,
        &parameters,
    )
    .unwrap()
    .with_untrusted_advice(&bytes, 4)
    .unwrap();
    builder.queue_port_calls(calls).unwrap();
    let mut builder = builder
        .with_validated_trace(&traced.execution.facts)
        .unwrap();
    for &fact in &traced.execution.facts {
        let _ = builder.push(fact).unwrap();
    }
    let _ = builder.finish().unwrap();
}

std::thread_local! {
    static INITIALIZATIONS: Cell<usize> = const { Cell::new(0) };
}

fn observe_initialization() {
    INITIALIZATIONS.with(|count| count.set(count.get() + 1));
}

fn check_run(traced: &Traced, run: &Run) {
    let preprocessing = traced.preprocessing.verifier();
    assert_eq!(run.certificates.len(), run.chunks.len() - 1);
    let mut receipts = Vec::new();
    for (index, chunk) in run.chunks.iter().enumerate() {
        let role = chunk.statement.continuation.as_ref().unwrap().role();
        assert_eq!(
            role,
            if index == 0 {
                Role::First
            } else if index + 1 == run.chunks.len() {
                Role::Last
            } else {
                Role::Middle
            }
        );
        let header = inspect(&chunk.proof, preprocessing, &chunk.statement).unwrap();
        let advice = header.advice().unwrap();
        assert_eq!(advice.digest, run.common.digest());
        assert_eq!(advice.identity, run.common.identity());
        INITIALIZATIONS.with(|count| count.set(0));
        let mut tape = None;
        let reads = ProofReads::capture(|| {
            tape = Some(with_recorded_init_observer(observe_initialization, || {
                replay_chunk_bytes::<RecordedTranscript, _>(VerifyRequest::chunk_bytes(
                    preprocessing,
                    &chunk.statement,
                    &chunk.proof,
                    Chunk(Some(&run.common)),
                ))
            })?);
            Ok(())
        })
        .unwrap();
        let transcript = tape.unwrap();
        assert_eq!(
            INITIALIZATIONS.with(Cell::get),
            if index == 0 { 2 } else { 1 }
        );
        super::super::check_advice_phases(
            &transcript,
            advice.identity.region(),
            advice.digest,
            &reads,
            role.has_input(),
            role.has_output(),
        );
        assert_eq!(
            transcript.grinds().last().map(|site| site.bits),
            Some(TERMINAL_CLOSING_BITS),
            "an advised proof ends on the terminal site"
        );
        let protection_draws = transcript
            .draws()
            .iter()
            .filter(|draw| draw.caller.file().ends_with("memory/read/verify.rs"))
            .collect::<Vec<_>>();
        let protection = protection_draws[2].event;
        let checked = inspect_checked(&chunk.proof, preprocessing, &chunk.statement).unwrap();
        let gamma = if checked.port_plan().writers().next().is_some() {
            assert!(transcript
                .grinds()
                .iter()
                .any(|grind| grind.event == protection + 1 && grind.bits != 0));
            assert!(matches!(
                transcript.events().get(protection + 2),
                Some(TranscriptEvent::Squeeze(WORD_BYTES))
            ));
            assert!(matches!(
                transcript.events().get(protection + 3),
                Some(TranscriptEvent::Challenges(values))
                    if values.len() == usize::from(header.log_K_ram())
            ));
            protection + 4
        } else {
            protection + 1
        };
        assert!(matches!(
            transcript.events().get(gamma),
            Some(TranscriptEvent::Challenges(values)) if values.len() == 1
        ));
        let native = advised_native_start(&chunk.proof, advice.identity.commitment().samples.len());
        assert!(native < header.body_offset());
        assert_eq!(header.body_offset() % 8, 0);
        let receipt = verify(VerifyRequest::chunk_bytes(
            preprocessing,
            &chunk.statement,
            &chunk.proof,
            Chunk(Some(&run.common)),
        ))
        .unwrap();
        assert!(receipt.seal().is_some());
        receipts.push(receipt);
    }
    let parameters = traced.preprocessing.registered_parameters().unwrap();
    let identity = Identity::from_preprocessing(preprocessing, parameters.id());
    for (offset, pair) in receipts.windows(2).enumerate() {
        let before = &run.chunks[offset];
        let after = &run.chunks[offset + 1];
        let outgoing = before.statement.continuation.as_ref().unwrap();
        let incoming = after.statement.continuation.as_ref().unwrap();
        assert_eq!(
            outgoing.pc_out(),
            Some(after.statement.continuation.as_ref().unwrap().pc_in())
        );
        assert_eq!(outgoing.r_out(), incoming.r_in());
        assert_eq!(outgoing.snapshot_out(), incoming.snapshot_in());
        verify_certificate(
            &SnapshotContext {
                identity,
                key_digest: preprocessing.snapshot_key_digest(),
                cut: (offset + 1) as u32,
            },
            pair[0].request_out().unwrap(),
            pair[1].request_in().unwrap(),
            &[pair[0].seal().unwrap(), pair[1].seal().unwrap()],
            &run.certificates[offset],
        )
        .unwrap();
    }
}

// keep: (c) a delayed first read must agree across one or two snapshot cuts
#[test]
fn advice_first_read_in_last_is_carried_across_one_and_two_verified_cuts() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    for delayed_chunks in [1, 2] {
        let mut bytes = vec![0; 267];
        bytes[264..].copy_from_slice(&[0x51, 0x62, 0x73]);
        let traced = delayed_read(&row, &bytes, 6, delayed_chunks);
        let advice = traced
            .statement
            .device
            .memory_layout
            .remapped_word_address(
                traced.statement.device.memory_layout.untrusted_advice_start + 264,
            )
            .unwrap();
        let first_read = traced
            .execution
            .facts
            .iter()
            .position(|fact| fact.ram_word_index == advice && fact.ram_pre_value != 0)
            .unwrap();
        assert!(first_read >= delayed_chunks << 6);
        let (mut run, logs) = wire_log::capture(|| prove_run(&traced, &bytes, 4).unwrap());
        assert_eq!(run.chunks.len(), delayed_chunks + 1);
        assert_eq!(
            inspect(
                &run.chunks[0].proof,
                &traced.preprocessing,
                &run.chunks[0].statement
            )
            .unwrap()
            .counts()
            .unwrap()
            .integer_counts[MOpcode::MUL as usize],
            1
        );
        check_run(&traced, &run);
        if delayed_chunks == 2 {
            let last = run.chunks.last_mut().unwrap();
            for at in super::super::ram_offsets(logs.last().unwrap()) {
                last.proof[at] ^= 1;
                assert!(verify(VerifyRequest::chunk_bytes(
                    traced.preprocessing.verifier(),
                    &last.statement,
                    &last.proof,
                    Chunk(Some(&run.common))
                ))
                .is_err());
                last.proof[at] ^= 1;
            }
            let receipt = verify(VerifyRequest::chunk_bytes(
                traced.preprocessing.verifier(),
                &last.statement,
                &last.proof,
                Chunk(Some(&run.common)),
            ))
            .unwrap();
            assert!(receipt.request_in().is_some());
            assert!(receipt.seal().is_some());
        }
    }
}

// keep: (e) each advised continuation role binds the genesis or imported header and all body ranges
#[test]
fn stream_binds_advised_continuation_roles() {
    use crate::stream_checks;
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let bytes = [0x37];
    let traced = delayed_read(&row, &bytes, 6, 2);
    let (run, logs) = wire_log::capture(|| prove_run(&traced, &bytes, 4).unwrap());
    assert_eq!(run.chunks.len(), 3);
    assert_eq!(logs.len(), run.chunks.len());
    let roles = [Role::First, Role::Middle, Role::Last];
    for ((chunk, items), role) in run.chunks.into_iter().zip(logs).zip(roles) {
        assert_eq!(chunk.statement.continuation.as_ref().unwrap().role(), role);
        let mut proof = chunk.proof;
        let check = |wire: &[u8]| {
            verify(VerifyRequest::chunk_bytes(
                traced.preprocessing.verifier(),
                &chunk.statement,
                wire,
                Chunk(Some(&run.common)),
            ))
            .map(drop)
        };
        check(&proof).unwrap();
        stream_checks::tiles(&items, proof.len());
        stream_checks::endpoints(&mut proof, &items, &check);
        stream_checks::blind(&mut proof, &check);
    }
}
