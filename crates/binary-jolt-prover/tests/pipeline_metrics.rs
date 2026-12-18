#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "invalid accounting and serialization fixtures fail the test"
)]

#[path = "support/pipeline_metrics.rs"]
mod pipeline_metrics;

use postcard::Error;
use serde_json::Value;
use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use pipeline_metrics::{
    Attempt, Boundary, Execution, ProofClock, ProofLink, ReadyKind, SerializationError,
    TerminalFailure, TraceCounters,
};

struct HostResult(Rc<Cell<bool>>);

impl Drop for HostResult {
    fn drop(&mut self) {
        self.0.set(true);
    }
}

#[test]
fn serialization_terminal_preserves_execution_and_rejects_empty_or_invalid_bytes() {
    let link = ProofLink {
        identity: 7,
        commit_epoch: Some(11),
        outer_epoch: Some(12),
        outcome: "Succeeded".into(),
    };
    let canonical = postcard::to_stdvec(&42_u64).unwrap();
    let fixtures = [Vec::new(), vec![0xff], canonical.clone()];
    let mut records = Vec::new();
    for (case, bytes) in fixtures.into_iter().enumerate() {
        let disposed = Rc::new(Cell::new(false));
        let mut attempt = Attempt::new();
        attempt.mark(Boundary::ProveEntry(ProofClock::Historical));
        attempt.mark(Boundary::ProofReturn);
        let (record, result) = attempt.serialize(
            HostResult(Rc::clone(&disposed)),
            Execution::Cuda(link.clone()),
            |_| Ok::<_, Error>(bytes),
            |bytes| postcard::from_bytes::<u64>(bytes),
        );
        assert!(disposed.get(), "host proof survives terminal return");
        let mut emitted = Vec::new();
        let result = record
            .emit_then_check(
                |terminal| {
                    emitted.push(terminal.identity);
                    Ok(())
                },
                || result,
            )
            .map(|((), checked)| checked);
        assert_eq!(emitted, [record.identity]);

        assert_eq!(record.execution, Execution::Cuda(link.clone()));
        assert!(record.serialization.is_some());
        match case {
            0 => {
                assert!(matches!(
                    result,
                    Err(SerializationError::InvalidSerializedProof)
                ));
                assert_eq!(record.outcome, "failed");
            }
            1 => {
                assert!(matches!(result, Err(SerializationError::Decode(_))));
                assert_eq!(record.outcome, "failed");
            }
            2 => {
                let checked = result.unwrap();
                assert_eq!(checked.bytes, canonical);
                assert_eq!(checked.decoded, 42);
                assert_eq!(record.outcome, "succeeded");
                assert!(record.cause.is_none());
            }
            _ => panic!("unexpected fixture"),
        }
        records.push(record);
    }
    assert!(records.iter().enumerate().all(|(index, record)| {
        records
            .iter()
            .skip(index + 1)
            .all(|other| record.identity != other.identity)
    }));
}

#[test]
fn serializer_error_disposes_host_result_and_keeps_its_typed_cause() {
    let disposed = Rc::new(Cell::new(false));
    let mut attempt = Attempt::new();
    attempt.mark(Boundary::ProveEntry(ProofClock::Historical));
    attempt.mark(Boundary::ProofReturn);
    let (record, result) = attempt.serialize(
        HostResult(Rc::clone(&disposed)),
        Execution::Cpu,
        |_| Err::<Vec<u8>, _>(Error::SerializeBufferFull),
        |bytes| postcard::from_bytes::<u64>(bytes),
    );
    assert!(disposed.get());
    assert!(matches!(
        result,
        Err(SerializationError::Serialization(
            Error::SerializeBufferFull
        ))
    ));
    assert_eq!(record.outcome, "failed");
    assert_eq!(record.execution, Execution::Cpu);
}

#[test]
fn setup_before_trace_is_inside_pipeline_and_pretrace_refusal_has_no_proof() {
    let start = Instant::now().checked_sub(Duration::from_secs(10)).unwrap();
    let mut attempt = Attempt::new_at(start);
    assert_eq!(attempt.start_instant(), start);
    attempt.mark_at(Boundary::TraceStart, start + Duration::from_secs(2));
    attempt.mark_at(Boundary::TraceSealed, start + Duration::from_secs(3));
    attempt.mark_at(
        Boundary::ProveEntry(ProofClock::SplitEntry),
        start + Duration::from_secs(4),
    );
    attempt.mark_at(Boundary::ProofReturn, start + Duration::from_secs(8));
    let record = attempt.fail_at(
        Execution::Cpu,
        TerminalFailure::Failed("execution failure".into()),
        start + Duration::from_secs(10),
    );
    assert_eq!(record.timestamps.pipeline_terminal, Duration::from_secs(10));
    let json: Value = serde_json::from_str(&record.json()).unwrap();
    assert_eq!(json["pre_trace_setup_s"], 2.0);
    assert_eq!(json["trace_s"], 1.0);
    assert!(json["prove_total_s"].is_null());
    assert_eq!(json["prove_body_s"], 4.0);
    assert_eq!(json["pipeline_total_s"], 10.0);
    assert_eq!(json["proof_clock"], "split_entry");

    let refused = Attempt::new_at(start).fail_at(
        Execution::ProofNotStarted,
        TerminalFailure::Refused("required capability absent".into()),
        start + Duration::from_secs(2),
    );
    assert_eq!(refused.timestamps.pipeline_terminal, Duration::from_secs(2));
    assert!(refused.timestamps.trace_start.is_none());
    assert!(refused.timestamps.prove_entry.is_none());
    assert_eq!(refused.execution, Execution::ProofNotStarted);
    assert_eq!(refused.outcome, "refused");
    let json: Value = serde_json::from_str(&refused.json()).unwrap();
    assert!(json["trace_s"].is_null());
    assert!(json["timestamps"]["t_proof_return"].is_null());
    let mut producer = Attempt::new_at(start);
    producer.mark_at(Boundary::TraceStart, start + Duration::from_secs(1));
    producer.mark_at(Boundary::ProofReturn, start + Duration::from_secs(3));
    let failed = producer.fail_at(
        Execution::Cuda(ProofLink {
            identity: 9,
            commit_epoch: None,
            outer_epoch: None,
            outcome: "Failed".into(),
        }),
        TerminalFailure::Failed("emitter failed after accepted ingress".into()),
        start + Duration::from_secs(4),
    );
    assert_eq!(failed.execution, Execution::ProofNotStarted);
    assert_eq!(
        failed.cause.as_deref(),
        Some("emitter failed after accepted ingress")
    );
    let json: Value = serde_json::from_str(&failed.json()).unwrap();
    assert_eq!(json["execution"]["kind"], "proof_not_started");
    assert_eq!(json["proof_clock"], "proof_not_started");
    assert!(json["timestamps"]["t_proof_return"].is_null());
    assert!(json["prove_total_s"].is_null());
    assert!(json["prove_body_s"].is_null());
}

#[test]
fn failure_receipt_escapes_transport_strings() {
    let cause = "driver \"refused\"\n\\context";
    let record = Attempt::new().fail(
        Execution::ProofNotStarted,
        TerminalFailure::Failed(cause.into()),
    );
    let json: Value = serde_json::from_str(&record.json()).unwrap();
    assert_eq!(json["cause"], cause);
}

#[test]
fn common_intervals_preserve_historical_clock_and_observed_work() {
    let start = Instant::now();
    for kind in [ReadyKind::FirstConsumer, ReadyKind::Device] {
        let mut attempt = Attempt::new_at(start);
        attempt.enable_common_intervals();
        for (boundary, seconds) in [
            (Boundary::TraceStart, 1),
            (Boundary::TraceLogStart, 2),
            (Boundary::TraceDone, 5),
            (Boundary::TraceSealed, 6),
            (Boundary::AdapterReplayDone, 7),
            (Boundary::ProveEntry(ProofClock::Historical), 8),
            (Boundary::Ready(kind), 9),
            (Boundary::ProofReturn, 11),
        ] {
            attempt.mark_at(boundary, start + Duration::from_secs(seconds));
        }
        let common = attempt.common_mut().unwrap();
        common.caller_exclusive_source = Some(Duration::from_secs(2));
        common.sink_callbacks = Some(Duration::from_secs(3));
        common.counters = TraceCounters {
            source_rows: 100,
            source_bytes_produced: 8000,
            source_instruction_visits: 150,
            adaptation_rows: 128,
            fact_bytes_produced: 11264,
            replay_rows: 128,
            canonical_bytes_produced: 11264,
            trace_h2d_accepted_bytes: Some(0),
            trace_h2d_completed_bytes: Some(0),
        };
        let record = attempt.fail_at(
            Execution::Cpu,
            TerminalFailure::Failed("fixture".into()),
            start + Duration::from_secs(12),
        );
        let json: Value = serde_json::from_str(&record.json()).unwrap();
        assert_eq!(json["version"], 2);
        assert_eq!(json["trace_s"], 5.0);
        assert_eq!(json["prove_body_s"], 3.0);
        let common = &json["common_intervals"];
        assert_eq!(common["source_trace_wall_s"], 3.0);
        assert_eq!(common["caller_exclusive_source_s"], 2.0);
        assert_eq!(common["sink_callbacks_s"], 3.0);
        assert_eq!(common["trace_adapter_replay_wall_s"], 5.0);
        assert_eq!(common["residual_after_source_s"], 4.0);
        assert_eq!(common["trace_to_ready_s"], 7.0);
        assert_eq!(common["proof_body_s"], 2.0);
        assert_eq!(common["total_s"], 12.0);
        assert_eq!(json["trace_counters"]["source_passes"], 1.5);
        assert_eq!(json["trace_counters"]["trace_h2d_completed_bytes"], 0);
    }
}

#[test]
fn common_intervals_refuse_unobserved_routes_without_changing_v1_receipts() {
    for route in ["groups", "cuda"] {
        let mut attempt = Attempt::new();
        assert!(attempt.enable_common_intervals_for_route(route).is_err());
        assert!(attempt.common_mut().is_none());
        let record = attempt.fail(
            Execution::ProofNotStarted,
            TerminalFailure::Refused(route.into()),
        );
        let json: Value = serde_json::from_str(&record.json()).unwrap();
        assert_eq!(json["version"], 1);
        assert!(json.get("common_intervals").is_none());
        assert!(json.get("trace_counters").is_none());
    }
    for route in ["cpu", "composed"] {
        let mut attempt = Attempt::new();
        attempt.enable_common_intervals_for_route(route).unwrap();
        assert!(attempt.common_mut().is_some());
    }
}
