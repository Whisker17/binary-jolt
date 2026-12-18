use std::fmt::{Display, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use thiserror::Error;

static NEXT_ATTEMPT: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofLink {
    pub identity: usize,
    pub commit_epoch: Option<u64>,
    pub outer_epoch: Option<u64>,
    pub outcome: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Execution {
    ProofNotStarted,
    Cpu,
    Cuda(ProofLink),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProofClock {
    Historical,
    SplitEntry,
}

#[derive(Clone, Copy, Debug)]
pub enum Boundary {
    TraceStart,
    TraceLogStart,
    TraceDone,
    AdapterReplayDone,
    Ready(ReadyKind),
    TraceSealed,
    ProveEntry(ProofClock),
    ProofReturn,
}

#[derive(Clone, Copy, Debug)]
pub enum ReadyKind {
    FirstConsumer,
    Device,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TraceCounters {
    pub source_rows: u64,
    pub source_bytes_produced: u64,
    pub source_instruction_visits: u64,
    pub adaptation_rows: u64,
    pub fact_bytes_produced: u64,
    pub replay_rows: u64,
    pub canonical_bytes_produced: u64,
    pub trace_h2d_accepted_bytes: Option<u64>,
    pub trace_h2d_completed_bytes: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CommonIntervals {
    pub trace_log_start: Option<Duration>,
    pub trace_done: Option<Duration>,
    pub adapter_replay_done: Option<Duration>,
    pub ready: Option<(Duration, ReadyKind)>,
    pub caller_exclusive_source: Option<Duration>,
    pub sink_callbacks: Option<Duration>,
    pub counters: TraceCounters,
}

#[derive(Debug)]
pub enum TerminalFailure {
    Refused(String),
    Failed(String),
}

#[derive(Debug, Error)]
pub enum SerializationError<E> {
    #[error("InvalidSerializedProof: serialization returned empty bytes")]
    InvalidSerializedProof,
    #[error("proof serialization failed: {0}")]
    Serialization(E),
    #[error("serialized proof shape validation failed: {0}")]
    Decode(E),
}

pub struct CheckedProof<D> {
    pub bytes: Vec<u8>,
    pub decoded: D,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Timestamps {
    pub trace_start: Option<Duration>,
    pub trace_sealed: Option<Duration>,
    pub prove_entry: Option<Duration>,
    pub proof_return: Option<Duration>,
    pub pipeline_terminal: Duration,
}

#[derive(Debug)]
pub struct PipelineRecord {
    pub identity: u64,
    pub execution: Execution,
    pub outcome: &'static str,
    pub cause: Option<String>,
    pub timestamps: Timestamps,
    pub proof_clock: Option<ProofClock>,
    pub serialization: Option<Duration>,
    pub common: Option<CommonIntervals>,
}

pub struct Attempt {
    identity: u64,
    start: Instant,
    timestamps: Timestamps,
    proof_clock: Option<ProofClock>,
    common: Option<CommonIntervals>,
}

impl Default for Attempt {
    fn default() -> Self {
        Self::new()
    }
}

impl Attempt {
    pub fn new() -> Self {
        Self::new_at(Instant::now())
    }

    pub fn new_at(start: Instant) -> Self {
        Self {
            identity: NEXT_ATTEMPT.fetch_add(1, Ordering::Relaxed),
            start,
            timestamps: Timestamps::default(),
            proof_clock: None,
            common: None,
        }
    }

    pub fn start_instant(&self) -> Instant {
        self.start
    }

    /// Common source endpoints are observed only on the production CPU/composed matrix.
    pub fn enable_common_intervals_for_route(&mut self, route: &str) -> Result<(), &'static str> {
        if !matches!(route, "cpu" | "composed") {
            return Err("common source intervals support cpu and composed routes");
        }
        self.enable_common_intervals();
        Ok(())
    }

    pub fn enable_common_intervals(&mut self) {
        self.common = Some(CommonIntervals::default());
    }

    pub fn common_mut(&mut self) -> Option<&mut CommonIntervals> {
        self.common.as_mut()
    }

    pub fn mark(&mut self, boundary: Boundary) {
        self.mark_at(boundary, Instant::now());
    }

    pub fn mark_at(&mut self, boundary: Boundary, at: Instant) {
        let elapsed = at.duration_since(self.start);
        match boundary {
            Boundary::TraceStart => self.timestamps.trace_start = Some(elapsed),
            Boundary::TraceLogStart => {
                if let Some(common) = &mut self.common {
                    common.trace_log_start = Some(elapsed);
                }
            }
            Boundary::TraceDone => {
                if let Some(common) = &mut self.common {
                    common.trace_done = Some(elapsed);
                }
            }
            Boundary::AdapterReplayDone => {
                if let Some(common) = &mut self.common {
                    common.adapter_replay_done = Some(elapsed);
                }
            }
            Boundary::Ready(kind) => {
                if let Some(common) = &mut self.common {
                    common.ready = Some((elapsed, kind));
                }
            }
            Boundary::TraceSealed => self.timestamps.trace_sealed = Some(elapsed),
            Boundary::ProveEntry(clock) => {
                self.timestamps.prove_entry = Some(elapsed);
                self.proof_clock = Some(clock);
            }
            Boundary::ProofReturn => self.timestamps.proof_return = Some(elapsed),
        }
    }

    pub fn fail(self, execution: Execution, failure: TerminalFailure) -> PipelineRecord {
        self.fail_at(execution, failure, Instant::now())
    }

    pub fn fail_at(
        self,
        execution: Execution,
        failure: TerminalFailure,
        terminal: Instant,
    ) -> PipelineRecord {
        let (outcome, cause) = match failure {
            TerminalFailure::Refused(cause) => ("refused", cause),
            TerminalFailure::Failed(cause) => ("failed", cause),
        };
        self.finish(execution, outcome, Some(cause), None, terminal)
    }

    // Execution has already returned through its own resource finalizer. This
    // wrapper owns only host results; it never settles or rewrites proof evidence.
    pub fn serialize<P, D, E: Display>(
        self,
        proof: P,
        execution: Execution,
        serialize: impl FnOnce(&P) -> Result<Vec<u8>, E>,
        decode: impl FnOnce(&[u8]) -> Result<D, E>,
    ) -> (
        PipelineRecord,
        Result<CheckedProof<D>, SerializationError<E>>,
    ) {
        let start = Instant::now();
        let result = serialize(&proof)
            .map_err(SerializationError::Serialization)
            .and_then(|bytes| {
                if bytes.is_empty() {
                    return Err(SerializationError::InvalidSerializedProof);
                }
                let decoded = decode(&bytes).map_err(SerializationError::Decode)?;
                Ok(CheckedProof { bytes, decoded })
            });
        drop(proof);
        let (outcome, cause) = match &result {
            Ok(_) => ("succeeded", None),
            Err(error) => ("failed", Some(error.to_string())),
        };
        let terminal = Instant::now();
        let record = self.finish(
            execution,
            outcome,
            cause,
            Some(terminal.duration_since(start)),
            terminal,
        );
        (record, result)
    }

    fn finish(
        mut self,
        execution: Execution,
        outcome: &'static str,
        cause: Option<String>,
        serialization: Option<Duration>,
        terminal: Instant,
    ) -> PipelineRecord {
        self.timestamps.pipeline_terminal = terminal.duration_since(self.start);
        let execution = if self.proof_clock.is_some() {
            execution
        } else {
            self.timestamps.proof_return = None;
            Execution::ProofNotStarted
        };
        PipelineRecord {
            identity: self.identity,
            execution,
            outcome,
            cause,
            timestamps: self.timestamps,
            proof_clock: self.proof_clock,
            serialization,
            common: self.common,
        }
    }
}

impl PipelineRecord {
    /// Emits the terminal once before fallible qualification of the returned proof.
    pub fn emit_then_check<R, D, E>(
        &self,
        emit: impl FnOnce(&Self) -> Result<R, E>,
        check: impl FnOnce() -> Result<D, E>,
    ) -> Result<(R, D), E> {
        let emitted = emit(self)?;
        Ok((emitted, check()?))
    }

    pub fn json(&self) -> String {
        let times = self.timestamps;
        let interval = |start: Option<Duration>, end: Option<Duration>| {
            start
                .zip(end)
                .and_then(|(start, end)| end.checked_sub(start))
        };
        let prove = interval(times.prove_entry, times.proof_return);
        let (historical, body, definition) = match self.proof_clock {
            Some(ProofClock::Historical) => (prove, prove, "historical_entry"),
            Some(ProofClock::SplitEntry) => (None, prove, "split_entry"),
            None => (None, None, "proof_not_started"),
        };
        let execution = match &self.execution {
            Execution::ProofNotStarted => "{\"kind\":\"proof_not_started\"}".to_owned(),
            Execution::Cpu => "{\"kind\":\"cpu\"}".to_owned(),
            Execution::Cuda(link) => format!(
                "{{\"kind\":\"cuda\",\"identity\":{},\"commit_epoch\":{},\"outer_epoch\":{},\"outcome\":{}}}",
                link.identity,
                optional(link.commit_epoch),
                optional(link.outer_epoch),
                quoted(&link.outcome),
            ),
        };
        let mut json = format!(
            "{{\"version\":{},\"attempt_identity\":{},\"pipeline_outcome\":{},\"cause\":{},\
             \"execution\":{},\"proof_clock\":{},\"pre_trace_setup_s\":{},\"trace_s\":{},\
             \"prove_total_s\":{},\"prove_body_s\":{},\"serialization_s\":{},\"pipeline_total_s\":{:.9},\
             \"timestamps\":{{\"t_pipeline_start\":0.0,\"t_trace_start\":{},\"t_trace_sealed\":{},\
             \"t_prove_entry\":{},\"t_proof_return\":{},\"t_pipeline_terminal\":{:.9}}}}}",
            if self.common.is_some() { 2 } else { 1 },
            self.identity,
            quoted(self.outcome),
            self.cause.as_deref().map_or_else(|| "null".into(), quoted),
            execution,
            quoted(definition),
            seconds(times.trace_start),
            seconds(interval(times.trace_start, times.trace_sealed)),
            seconds(historical),
            seconds(body),
            seconds(self.serialization),
            times.pipeline_terminal.as_secs_f64(),
            seconds(times.trace_start),
            seconds(times.trace_sealed),
            seconds(times.prove_entry),
            seconds(times.proof_return),
            times.pipeline_terminal.as_secs_f64(),
        );
        if let Some(common) = self.common {
            let counters = common.counters;
            let ready = common.ready.map(|(time, _)| time);
            let common_json = serde_json::json!({
                "common_intervals": {
                    "version": 1,
                    "t_trace_log_start": common.trace_log_start.map(|time| time.as_secs_f64()),
                    "t_trace_done": common.trace_done.map(|time| time.as_secs_f64()),
                    "t_adapter_replay_done": common.adapter_replay_done.map(|time| time.as_secs_f64()),
                    "t_ready": ready.map(|time| time.as_secs_f64()),
                    "ready_kind": common.ready.map(|(_, kind)| match kind {
                        ReadyKind::FirstConsumer => "first_consumer",
                        ReadyKind::Device => "device",
                    }),
                    "ready_status": if common.ready.is_some() { "observed" } else { "boundary_not_reached" },
                    "source_trace_wall_s": interval(common.trace_log_start, common.trace_done).map(|time| time.as_secs_f64()),
                    "caller_exclusive_source_s": common.caller_exclusive_source.map(|time| time.as_secs_f64()),
                    "sink_callbacks_s": common.sink_callbacks.map(|time| time.as_secs_f64()),
                    "trace_adapter_replay_wall_s": interval(common.trace_log_start, common.adapter_replay_done).map(|time| time.as_secs_f64()),
                    "residual_after_source_s": interval(common.trace_done, ready).map(|time| time.as_secs_f64()),
                    "trace_to_ready_s": interval(common.trace_log_start, ready).map(|time| time.as_secs_f64()),
                    "proof_body_s": interval(ready, times.proof_return).map(|time| time.as_secs_f64()),
                    "total_s": times.pipeline_terminal.as_secs_f64(),
                    "overlap": "source_workers_can_overlap_synchronous_sink_callbacks",
                    "caller_exclusive_source_definition": "source_started_to_source_done_minus_synchronous_sink_push_wall",
                    "sink_callbacks_definition": "synchronous_sink_push_and_finish_wall_including_replay_and_emission",
                },
                "trace_counters": {
                    "source_rows": counters.source_rows,
                    "rows_emitted": counters.replay_rows,
                    "source_bytes_produced": counters.source_bytes_produced,
                    "source_instruction_visits": counters.source_instruction_visits,
                    "source_passes": (counters.source_rows != 0).then(|| counters.source_instruction_visits as f64 / counters.source_rows as f64),
                    "trace_passes": {
                        "source": (counters.source_rows != 0).then(|| counters.source_instruction_visits as f64 / counters.source_rows as f64),
                        "adaptation": (counters.replay_rows != 0).then(|| counters.adaptation_rows as f64 / counters.replay_rows as f64),
                        "replay": (counters.replay_rows != 0).then_some(1.0),
                        "validation": null,
                    },
                    "adaptation_rows": counters.adaptation_rows,
                    "fact_bytes_produced": counters.fact_bytes_produced,
                    "replay_rows": counters.replay_rows,
                    "canonical_bytes_produced": counters.canonical_bytes_produced,
                    "trace_passes_scope": "source_instruction_visits_adaptation_rows_and_replay_rows",
                    "validation_rows": null,
                    "validation_rows_status": "not_observed_separately",
                    "trace_h2d_accepted_bytes": counters.trace_h2d_accepted_bytes,
                    "trace_h2d_completed_bytes": counters.trace_h2d_completed_bytes,
                    "h2d_scope": "pipeline_start_to_ready",
                },
            }).to_string();
            let _ = json.pop();
            json.push(',');
            json.push_str(common_json.trim_start_matches('{'));
        }
        json
    }
}

fn optional(value: Option<u64>) -> String {
    value.map_or_else(|| "null".into(), |value| value.to_string())
}

fn seconds(value: Option<Duration>) -> String {
    value.map_or_else(
        || "null".into(),
        |value| format!("{:.9}", value.as_secs_f64()),
    )
}

fn quoted(value: &str) -> String {
    let mut json = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => json.push_str("\\\""),
            '\\' => json.push_str("\\\\"),
            ch if ch.is_control() => {
                let _ = write!(json, "\\u{:04x}", u32::from(ch));
            }
            ch => json.push(ch),
        }
    }
    json.push('"');
    json
}
