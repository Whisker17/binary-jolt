//! Standalone runner marker schema for continuation block streams.
//!
//! Emits `stage-timings.jsonl` rows (`exclusive_receipt`,
//! `exclusive_summary`, and `runner_failure`) for per-cut sealing, worker waits,
//! wire codecs, decoded verification, and final `FlatDecoded` join.

use std::cell::Cell;
use std::env;
use std::ops::Range;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    OnceLock,
};
use std::time::Instant;

use binary_jolt_verifier::{continuation::Role, HashSuite};
use serde_json::{json, Value};

pub(crate) const MODEL_VERSION: u32 = 1;
/// Independent per-cut seal forecast from the 200-350 ms RTX 5090 target.
pub(crate) const SEAL_FORECAST_MS: f64 = 350.0;
pub(crate) const PROOF_WIRE_FORECAST_MS: f64 = 1.5;
pub(crate) const PUBLISH_VERIFY_FORECAST_MS: f64 = 8.0;
pub(crate) const CERT_WIRE_FORECAST_MS: f64 = 0.5;
pub(crate) const CERT_WAIT_FORECAST_MS: f64 = 0.05;
pub(crate) const JOIN_DIRECTORY_MS: f64 = 0.10;
pub(crate) const JOIN_COMPONENT_MS: f64 = 8.0;
pub(crate) const JOIN_SEAM_MS: f64 = 2.0;
pub(crate) const JOIN_OTHER_MS: f64 = 0.20;
const CHUNK_CPU_CAP_MS: f64 = 10.0;

static CLOCK_ORIGIN: OnceLock<Instant> = OnceLock::new();
static NEXT_THREAD: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static THREAD_ID: Cell<u64> = const { Cell::new(0) };
}

/// Process-calibrated monotonic timestamp in nanoseconds.
pub(crate) fn monotonic_ns() -> u64 {
    instant_to_ns(Instant::now())
}

/// Converts a captured monotonic [`Instant`] onto the process-calibrated timeline.
pub(crate) fn instant_to_ns(instant: Instant) -> u64 {
    let origin = CLOCK_ORIGIN.get_or_init(|| instant);
    instant.saturating_duration_since(*origin).as_nanos() as u64
}

/// Converts a captured `[start, end)` [`Instant`] interval to nanoseconds.
pub(crate) fn instant_range_ns(interval: &Range<Instant>) -> Range<u64> {
    let start = instant_to_ns(interval.start);
    let end = instant_to_ns(interval.end).max(start);
    start..end
}

fn host_thread_id() -> u64 {
    THREAD_ID.with(|cell| {
        let id = cell.get();
        if id != 0 {
            return id;
        }
        let assigned = NEXT_THREAD.fetch_add(1, Ordering::Relaxed);
        cell.set(assigned);
        assigned
    })
}

/// Forecasted inclusive wall time `J = 0.20 + 0.10*n + 8*n + 2*s` ms for
/// `FlatDecoded` join over `chunks` cuts (`s = n - 1` seams).
pub(crate) fn join_forecast_ms(chunks: usize) -> f64 {
    let n = chunks as f64;
    let s = chunks.saturating_sub(1) as f64;
    JOIN_OTHER_MS + JOIN_DIRECTORY_MS * n + JOIN_COMPONENT_MS * n + JOIN_SEAM_MS * s
}

fn suite_name(suite: HashSuite) -> &'static str {
    match suite {
        HashSuite::Sha3_256 => "sha3_256",
        HashSuite::Keccak256 => "keccak256",
    }
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::Single => "single",
        Role::First => "first",
        Role::Middle => "middle",
        Role::Last => "last",
    }
}

fn resolve_sha() -> String {
    env::var("BINARY_JOLT_VRAM_SHA")
        .ok()
        .or_else(|| env::var("BINARY_JOLT_AUDIT_SHA").ok())
        .filter(|sha| sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
        .unwrap_or_else(|| "0".repeat(40))
}

fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

/// Session identity matching the `stage-timings.jsonl` header schema.
#[derive(Clone, Debug)]
pub(crate) struct RunnerMarkerSession {
    pub(crate) run: String,
    pub(crate) sha: String,
    pub(crate) device: u32,
    pub(crate) suite: HashSuite,
    pub(crate) workload: String,
    pub(crate) route: String,
    pub(crate) generation: u64,
    pub(crate) pass: u32,
    pub(crate) warm: bool,
    pub(crate) diagnostic: bool,
}

impl RunnerMarkerSession {
    pub(crate) fn new(run: &str, workload: &str, route: &str, suite: HashSuite) -> Self {
        let run = if run.is_empty() {
            format!("runner-{}-{}", std::process::id(), monotonic_ns())
        } else {
            run.to_owned()
        };
        Self {
            run,
            sha: resolve_sha(),
            device: 0,
            suite,
            workload: workload.to_owned(),
            route: route.to_owned(),
            generation: 1,
            pass: 1,
            warm: false,
            diagnostic: true,
        }
    }

    fn row(&self, kind: &'static str, cut: u32, role: &'static str, extra: Value) -> Value {
        let mut row = json!({
            "kind": kind,
            "run": self.run,
            "sha": self.sha,
            "device": self.device,
            "suite": suite_name(self.suite),
            "workload": self.workload,
            "cut": cut,
            "role": role,
            "route": self.route,
            "generation": self.generation,
            "pass": self.pass,
            "warm": self.warm,
            "diagnostic": self.diagnostic,
            "model_version": MODEL_VERSION,
        });
        if let (Some(map), Value::Object(extra)) = (row.as_object_mut(), extra) {
            map.extend(extra);
        }
        row
    }
}

/// Exclusive per-chunk intervals recorded on the publishing host thread.
pub(crate) struct ChunkIntervals {
    pub(crate) index: u32,
    pub(crate) role: Role,
    pub(crate) seal_ns: Range<u64>,
    pub(crate) certificate_wait_ns: Option<Range<u64>>,
    pub(crate) proof_wire_ns: Range<u64>,
    pub(crate) proof_wire_bytes: u64,
    pub(crate) verify_ns: Range<u64>,
    pub(crate) certificate_wire_ns: Option<Range<u64>>,
    pub(crate) certificate_wire_bytes: u64,
}

/// Accumulates exclusive runner intervals, checks independent per-call and
/// per-block gates, and emits marker JSONL rows in strict execution order.
pub(crate) struct RunnerMarkerLedger {
    session: RunnerMarkerSession,
    wall_start_ns: u64,
    next_completion: u64,
    chunks: usize,
    seams: usize,
    covered_ns: u64,
    proof_wire_ns: u64,
    verify_ns: u64,
    certificate_wire_ns: u64,
    certificate_wait_ns: u64,
    join_ns: Option<u64>,
    released: bool,
    failed_completions: Vec<u64>,
}

impl RunnerMarkerLedger {
    pub(crate) fn new(session: RunnerMarkerSession) -> Self {
        Self {
            session,
            wall_start_ns: monotonic_ns(),
            next_completion: 0,
            chunks: 0,
            seams: 0,
            covered_ns: 0,
            proof_wire_ns: 0,
            verify_ns: 0,
            certificate_wire_ns: 0,
            certificate_wait_ns: 0,
            join_ns: None,
            released: false,
            failed_completions: Vec::new(),
        }
    }

    pub(crate) fn mark_released(&mut self) {
        self.released = true;
    }

    pub(crate) fn record_chunk(
        &mut self,
        chunk: ChunkIntervals,
        emit: &mut dyn FnMut(Value) -> Result<(), String>,
    ) -> Result<(), String> {
        let role = role_name(chunk.role);
        self.emit_receipt(
            chunk.index,
            role,
            "continuation.seal",
            chunk.index,
            Some((chunk.seal_ns, 0)),
            SEAL_FORECAST_MS,
            2.0 * SEAL_FORECAST_MS,
            &[],
            emit,
        )?;
        match chunk.certificate_wait_ns {
            Some(ns) => {
                let wait_ns = ns.end.saturating_sub(ns.start);
                self.certificate_wait_ns = self.certificate_wait_ns.saturating_add(wait_ns);
                self.emit_receipt(
                    chunk.index,
                    role,
                    "continuation.certificate.wait",
                    chunk.index,
                    Some((ns, 0)),
                    CERT_WAIT_FORECAST_MS,
                    2.0 * CERT_WAIT_FORECAST_MS,
                    &[],
                    emit,
                )?;
            }
            None => {
                self.emit_receipt(
                    chunk.index,
                    role,
                    "continuation.certificate.wait",
                    chunk.index,
                    None,
                    0.0,
                    0.0,
                    &[],
                    emit,
                )?;
            }
        }
        let pw_ns = chunk
            .proof_wire_ns
            .end
            .saturating_sub(chunk.proof_wire_ns.start);
        self.proof_wire_ns = self.proof_wire_ns.saturating_add(pw_ns);
        self.emit_receipt(
            chunk.index,
            role,
            "continuation.block.publish.proof_wire",
            chunk.index,
            Some((chunk.proof_wire_ns.clone(), chunk.proof_wire_bytes)),
            PROOF_WIRE_FORECAST_MS,
            2.0 * PROOF_WIRE_FORECAST_MS,
            &[("c1.cpu_cap_10ms", CHUNK_CPU_CAP_MS)],
            emit,
        )?;
        let verify_elapsed = chunk.verify_ns.end.saturating_sub(chunk.verify_ns.start);
        self.verify_ns = self.verify_ns.saturating_add(verify_elapsed);
        self.emit_receipt(
            chunk.index,
            role,
            "continuation.block.publish.verify",
            chunk.index,
            Some((chunk.verify_ns.clone(), 0)),
            PUBLISH_VERIFY_FORECAST_MS,
            2.0 * PUBLISH_VERIFY_FORECAST_MS,
            &[("c1.cpu_cap_10ms", CHUNK_CPU_CAP_MS)],
            emit,
        )?;
        match chunk.certificate_wire_ns {
            Some(ns) => {
                let cw_ns = ns.end.saturating_sub(ns.start);
                self.certificate_wire_ns = self.certificate_wire_ns.saturating_add(cw_ns);
                self.seams += 1;
                self.emit_receipt(
                    chunk.index,
                    role,
                    "continuation.block.publish.certificate_wire",
                    chunk.index,
                    Some((ns, chunk.certificate_wire_bytes)),
                    CERT_WIRE_FORECAST_MS,
                    2.0 * CERT_WIRE_FORECAST_MS,
                    &[("c1.cpu_cap_10ms", CHUNK_CPU_CAP_MS)],
                    emit,
                )?;
            }
            None => {
                self.emit_receipt(
                    chunk.index,
                    role,
                    "continuation.block.publish.certificate_wire",
                    chunk.index,
                    None,
                    0.0,
                    0.0,
                    &[],
                    emit,
                )?;
            }
        }
        self.chunks += 1;
        Ok(())
    }

    pub(crate) fn record_join_and_summary(
        &mut self,
        join_ns: Range<u64>,
        emit: &mut dyn FnMut(Value) -> Result<(), String>,
    ) -> Result<(), String> {
        let elapsed = join_ns.end.saturating_sub(join_ns.start);
        self.join_ns = Some(elapsed);
        let forecast = join_forecast_ms(self.chunks);
        let limit = 2.0 * forecast;
        let cut = u32::try_from(self.chunks).unwrap_or(u32::MAX);
        self.emit_receipt(
            cut,
            "join",
            "continuation.block.join",
            0,
            Some((join_ns, 0)),
            forecast,
            limit,
            &[],
            emit,
        )?;
        let wall_ns = monotonic_ns().saturating_sub(self.wall_start_ns).max(1);
        let covered_ns = self.covered_ns.min(wall_ns);
        let unexplained_ns = wall_ns.saturating_sub(covered_ns);
        let proof_wire_ms = ns_to_ms(self.proof_wire_ns);
        let publish_verify_ms = ns_to_ms(self.verify_ns);
        let certificate_wire_ms = ns_to_ms(self.certificate_wire_ns);
        let certificate_wait_ms = ns_to_ms(self.certificate_wait_ns);
        let join_ms = ns_to_ms(elapsed);
        let proof_wire_limit_ms = 2.0 * PROOF_WIRE_FORECAST_MS * self.chunks as f64;
        let publish_verify_limit_ms = 2.0 * PUBLISH_VERIFY_FORECAST_MS * self.chunks as f64;
        let certificate_wire_limit_ms = 2.0 * CERT_WIRE_FORECAST_MS * self.seams as f64;
        let join_within_limit = join_ms <= limit;
        let all_within_limits = self.failed_completions.is_empty()
            && join_within_limit
            && proof_wire_ms <= proof_wire_limit_ms
            && publish_verify_ms <= publish_verify_limit_ms
            && certificate_wire_ms <= certificate_wire_limit_ms;
        let summary = self.session.row(
            "exclusive_summary",
            cut,
            "join",
            json!({
                "wall_ns": wall_ns,
                "covered_ns": covered_ns,
                "concurrent_ns": 0_u64,
                "unexplained_ns": unexplained_ns,
                "unexplained_pct": unexplained_ns as f64 / wall_ns as f64 * 100.0,
                "chunks": self.chunks,
                "seams": self.seams,
                "proof_wire_ms": proof_wire_ms,
                "proof_wire_limit_ms": proof_wire_limit_ms,
                "publish_verify_ms": publish_verify_ms,
                "publish_verify_limit_ms": publish_verify_limit_ms,
                "certificate_wire_ms": certificate_wire_ms,
                "certificate_wire_limit_ms": certificate_wire_limit_ms,
                "certificate_wait_ms": certificate_wait_ms,
                "join_ms": join_ms,
                "join_forecast_ms": forecast,
                "join_limit_ms": limit,
                "join_within_limit": join_within_limit,
                "join_share_pct": elapsed as f64 / wall_ns as f64 * 100.0,
                "released": self.released,
                "verified": true,
                "all_within_limits": all_within_limits,
                "failed_completions": self.failed_completions,
            }),
        );
        emit(summary)
    }

    pub(crate) fn record_failure(
        &self,
        stage: &'static str,
        cut: u32,
        error: &str,
        emit: &mut dyn FnMut(Value) -> Result<(), String>,
    ) {
        let row = self.session.row(
            "runner_failure",
            cut,
            if self.released { "join" } else { "stream" },
            json!({
                "stage": stage,
                "published_chunks": self.chunks,
                "published_certificates": self.seams,
                "released": self.released,
                "verified": false,
                "error": error,
                "timestamp_ns": monotonic_ns(),
            }),
        );
        let _ = emit(row);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fields of the exclusive_receipt event"
    )]
    fn emit_receipt(
        &mut self,
        cut: u32,
        role: &'static str,
        operation: &'static str,
        occurrence: u32,
        observed: Option<(Range<u64>, u64)>,
        predicted_ms: f64,
        limit_ms: f64,
        extra_guards: &[(&'static str, f64)],
        emit: &mut dyn FnMut(Value) -> Result<(), String>,
    ) -> Result<(), String> {
        let id = self.next_completion;
        self.next_completion += 1;
        let exclusive_ns = observed
            .as_ref()
            .map_or(0, |(ns, _)| ns.end.saturating_sub(ns.start));
        if observed.is_some() {
            self.covered_ns = self.covered_ns.saturating_add(exclusive_ns);
        }
        let within_forecast = (exclusive_ns as f64) <= limit_ms * 1e6;
        let guards: Vec<Value> = extra_guards
            .iter()
            .map(|&(name, cap_ms)| {
                let passed = (exclusive_ns as f64) <= cap_ms * 1e6;
                json!({
                    "name": name,
                    "predicted_ms": cap_ms / 2.0,
                    "limit_ms": cap_ms,
                    "passed": passed,
                })
            })
            .collect();
        let within_guards = extra_guards
            .iter()
            .all(|&(_, cap_ms)| (exclusive_ns as f64) <= cap_ms * 1e6);
        let passed = within_forecast && within_guards;
        if !passed {
            self.failed_completions.push(id);
        }
        let row = self.session.row(
            "exclusive_receipt",
            cut,
            role,
            json!({
                "clock_kind": "host_thread",
                "clock_id": host_thread_id(),
                "invocation": 1_u64,
                "node": id,
                "part": 0_u32,
                "group": "continuation",
                "operation": operation,
                "occurrence": occurrence,
                "oracle": 0_u64,
                "completion": id,
                "parent": Value::Null,
                "absent": observed.is_none(),
                "start_ns": observed.as_ref().map(|(ns, _)| ns.start),
                "end_ns": observed.as_ref().map(|(ns, _)| ns.end),
                "outer_ns": exclusive_ns,
                "deducted_ns": 0_u64,
                "exclusive_ns": exclusive_ns,
                "predicted_ms": predicted_ms,
                "limit_ms": limit_ms,
                "within_forecast": within_forecast,
                "within_guards": within_guards,
                "verdict": if passed { "pass" } else { "fail" },
                "guards": guards,
                "work": observed.as_ref().map(|&(_, bytes)| json!({
                    "capacity": 1_u64,
                    "count": 1_u64,
                    "bytes": bytes,
                })),
                "trials": 0_u64,
                "cache_hits": 0_u64,
                "fences": 0_u64,
                "device_peaks": Value::Null,
                "measured_vram_mib": Value::Null,
                "out_of_arena_bytes": Value::Null,
            }),
        );
        emit(row)
    }
}
