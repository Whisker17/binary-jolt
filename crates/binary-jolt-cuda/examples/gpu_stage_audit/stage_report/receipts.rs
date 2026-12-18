//! Native `stage-timings.jsonl` writers for exclusive interval receipts and
//! statically declared router Cycles and host-stage timing gates.

use std::collections::BTreeMap;
use std::env;
use std::ops::Range;
use std::process::Command;

use binary_jolt_cuda::device::schedule::receipts::{
    account, Clock, Declaration, Guard, Invalid, Key, Measurement, Receipt, Report, Session,
    VramSummary, Work,
};
use binary_jolt_cuda::device::telemetry::monotonic_ns;
use binary_jolt_verifier::continuation::Role;
use serde_json::{json, Value};

use crate::timing::Run;
use crate::{mib, Failure};

const BW_B_PER_MS: f64 = 1.79e9;
const PROD_PER_MS: f64 = 136.3e6;
pub(crate) const WORKER_SPAN: &str = "continuation.certificate.worker";

fn parse_sha(hex: &str) -> Option<[u8; 20]> {
    let hex = hex.trim();
    if hex.len() != 40 || !hex.is_ascii() {
        return None;
    }
    let mut sha = [0u8; 20];
    for (i, slot) in sha.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
    }
    (sha != [0u8; 20]).then_some(sha)
}

pub(crate) fn resolve_audit_sha() -> Result<[u8; 20], Failure> {
    if let Some(sha) = option_env!("BINARY_JOLT_VRAM_SHA")
        .and_then(parse_sha)
        .or_else(|| {
            env::var("BINARY_JOLT_AUDIT_SHA")
                .ok()
                .as_deref()
                .and_then(parse_sha)
        })
    {
        return Ok(sha);
    }
    let out = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .map_err(|e| format!("failed to resolve git SHA: {e}"))?;
    out.status
        .success()
        .then(|| parse_sha(&String::from_utf8_lossy(&out.stdout)))
        .flatten()
        .ok_or_else(|| "invalid git SHA for diagnostic receipts".into())
}

pub(crate) fn resolve_audit_run_id() -> String {
    env::var("BINARY_JOLT_VRAM_RUN")
        .ok()
        .and_then(|v| v.split('\t').next().map(str::to_owned))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("audit-{}-{}", std::process::id(), monotonic_ns()))
}

fn extend_session(session: Session<'_>, sha: &str, kind: &'static str, extra: Value) -> Value {
    let mut row = json!({
        "kind": kind, "run": session.run, "sha": sha, "device": session.device,
        "suite": session.suite_name(), "workload": session.workload, "cut": session.cut,
        "role": session.role_name(), "route": session.route, "generation": session.generation,
        "pass": session.pass, "warm": session.warm, "diagnostic": session.diagnostic,
        "model_version": session.model_version,
    });
    if let (Some(map), Value::Object(extra)) = (row.as_object_mut(), extra) {
        map.extend(extra);
    }
    row
}

/// Accounts for one pass of exclusive receipts and renders deterministic
/// `stage-timings.jsonl` records (one per declared completion plus a summary).
pub(crate) fn emit_exclusive_receipts(
    session: Session<'_>,
    wall: Range<u64>,
    plan: &[Declaration<'_>],
    receipts: &[Receipt<'_>],
    chunk_wall_ns: Option<u64>,
    vram: Option<VramSummary>,
) -> Result<(Report, Vec<Value>), Invalid> {
    if session.role != Role::Single && chunk_wall_ns.is_none_or(|w| w == 0) {
        return Err(Invalid::Wall);
    }
    let report = account(session, wall, plan, receipts)?;
    let sha = session.sha_hex();
    let by_id: BTreeMap<_, _> = receipts.iter().map(|r| (r.key.completion, r)).collect();
    let mut rows = Vec::with_capacity(plan.len() + 1);
    for decl in plan {
        let key = decl.key;
        let charge = report.by_completion[&key.completion];
        let m = by_id[&key.completion].measurement.as_ref();
        let peaks = m.and_then(|m| m.device_peaks);
        let (clock_kind, clock_id) = match key.clock {
            Clock::HostThread(id) => ("host_thread", id),
            Clock::DeviceStream(id) => ("device_stream", id),
        };
        let guards: Vec<_> = decl
            .guards
            .iter()
            .map(|g| {
                json!({
                    "name": g.name, "predicted_ms": g.predicted_ms,
                    "limit_ms": g.limit_ms, "passed": g.within_limit(charge.exclusive_ns),
                })
            })
            .collect();
        rows.push(extend_session(
            session,
            &sha,
            "exclusive_receipt",
            json!({
                "clock_kind": clock_kind, "clock_id": clock_id, "invocation": key.invocation,
                "node": key.node, "part": key.part, "group": key.group, "operation": key.operation,
                "occurrence": key.occurrence, "oracle": key.oracle, "completion": key.completion,
                "parent": decl.parent, "absent": m.is_none(),
                "start_ns": m.map(|m| m.ns.start), "end_ns": m.map(|m| m.ns.end),
                "outer_ns": charge.outer_ns, "deducted_ns": charge.deducted_ns,
                "exclusive_ns": charge.exclusive_ns, "predicted_ms": charge.predicted_ms,
                "limit_ms": charge.limit_ms, "within_forecast": charge.within_forecast(),
                "within_guards": charge.within_guards, "verdict": charge.verdict(),
                "guards": guards,
                "work": m.map(|m| json!({
                    "capacity": m.work.capacity, "count": m.work.count, "bytes": m.work.bytes,
                })),
                "trials": m.map_or(0, |m| m.trials), "cache_hits": m.map_or(0, |m| m.cache_hits),
                "fences": m.map_or(0, |m| m.fences),
                "device_peaks": peaks.map(|(l, d)| json!({ "live_bytes": l, "device_bytes": d })),
                "measured_vram_mib": peaks.map(|(_, d)| mib(d)),
                "out_of_arena_bytes": peaks.map(|(l, d)| d - l),
            }),
        ));
    }
    let unexplained_pct = if report.wall_ns > 0 {
        report.unexplained_ns as f64 / report.wall_ns as f64 * 100.0
    } else {
        0.0
    };
    rows.push(extend_session(
        session,
        &sha,
        "exclusive_summary",
        json!({
            "wall_ns": report.wall_ns, "chunk_wall_ns": chunk_wall_ns,
            "covered_ns": report.covered_ns, "concurrent_ns": report.concurrent_ns,
            "unexplained_ns": report.unexplained_ns, "unexplained_pct": unexplained_pct,
            "all_within_limits": report.all_within_limits(),
            "failed_completions": report.failed_completions(),
            "baseline_used_bytes": vram.map(|v| v.baseline_used_bytes),
            "peak_live_arena_bytes": vram.map(|v| v.peak_live_arena_bytes),
            "measured_vram_mib": vram.map(|v| mib(v.max_used_bytes)),
            "out_of_arena_bytes": vram.map(|v| v.max_out_of_arena_bytes),
            "vram_samples": vram.map(|v| v.vram_samples),
        }),
    ));
    Ok((report, rows))
}

/// Freezes the expected host-thread stages (`(stage_name, is_worker)`) from a
/// pre-diagnostic baseline run before executing the diagnostic pass.
pub(crate) fn planned_host_stages(
    baseline: &Run,
    include_worker: bool,
) -> Vec<(&'static str, bool)> {
    let mut children: Vec<_> = baseline
        .spans
        .iter()
        .filter(|s| {
            baseline.root.is_some() && s.parent == baseline.root && s.name != "continuation.genesis"
        })
        .collect();
    children.sort_by_key(|s| s.seq);
    let mut stages: Vec<_> = children.into_iter().map(|s| (s.name, false)).collect();
    if include_worker {
        stages.push((WORKER_SPAN, true));
    }
    stages
}

/// Frozen pre-run native Cycles and static host-stage expectations (ms).
#[derive(Clone, Debug)]
pub(crate) struct FrozenRouterPlan {
    expected_rounds: u32,
    round_ms: Vec<f64>,
    round_guards: Vec<[Guard; 1]>,
    control_ms: f64,
    control_guards: [Guard; 1],
    grind_guards: [Guard; 1],
    terminal_ms: f64,
    terminal_guards: [Guard; 1],
    host_stage_ms: f64,
    expected_host_stages: Vec<(&'static str, bool)>,
}

impl FrozenRouterPlan {
    pub(crate) fn new(
        log_t: u8,
        expect_router_cycles: bool,
        host_baseline_ms: f64,
        expected_host_stages: Vec<(&'static str, bool)>,
    ) -> Self {
        let t = 1u64 << log_t;
        let n = t as f64;
        let model = |b: f64, p: f64, c: f64| 1.5 * (b / BW_B_PER_MS).max(p / PROD_PER_MS) + c;
        let tail_n = (t / 8).saturating_sub(1).max(1) as f64;
        let tail_each = model(96.0 * 13.0 * tail_n, 59.0 * tail_n, 0.22)
            / f64::from(log_t.saturating_sub(3).max(1));
        let round_ms: Vec<f64> = (0..log_t)
            .map(|r| match r {
                0 => model(136.0 * n, 25.5 * n, 0.08),
                1 => model(164.0 * n, 14.75 * n, 0.02),
                2 => model(136.0 * n, 8.875 * n, 0.02),
                _ => tail_each,
            })
            .collect();
        let round_guards = round_ms
            .iter()
            .map(|&ms| [Guard::from_forecast("ic4.router_cycles.round", ms)])
            .collect();
        let control_ms = 0.65 + if log_t < 26 { 0.40 } else { 0.0 };
        let terminal_ms = model(52.0 * n, 10.0 * n + 13.0 * 16_384.0, 0.12);
        Self {
            expected_rounds: if expect_router_cycles {
                u32::from(log_t)
            } else {
                0
            },
            round_ms,
            round_guards,
            control_ms,
            control_guards: [Guard::from_forecast(
                "ic4.router_cycles.control",
                control_ms,
            )],
            grind_guards: [Guard::from_forecast("ic4.router_cycles.grind", 0.25)],
            terminal_ms,
            terminal_guards: [Guard::from_forecast(
                "ic4.router_cycles.terminal",
                terminal_ms,
            )],
            host_stage_ms: host_baseline_ms.max(1.0),
            expected_host_stages,
        }
    }

    fn router_budget(&self, phase: &str, index: u64) -> Option<(f64, &[Guard])> {
        match phase {
            "graph" | "interpret" => Some((self.control_ms, &self.control_guards)),
            "round" => usize::try_from(index)
                .ok()
                .and_then(|i| Some((*self.round_ms.get(i)?, self.round_guards.get(i)?.as_slice()))),
            "grind" => Some((0.25, &self.grind_guards)),
            "terminal" => Some((self.terminal_ms, &self.terminal_guards)),
            _ => None,
        }
    }
}

/// Validates scheduled router steps and static host/worker stages against pre-run
/// declarations, accounting for the full proof wall across all clocks.
pub(crate) fn router_proof_receipts<'a>(
    session: Session<'a>,
    plan: &'a FrozenRouterPlan,
    run: &'a Run,
    chunk_wall_ns: Option<u64>,
    vram: Option<VramSummary>,
) -> Result<(Report, Vec<Value>), Invalid> {
    let wall = run.wall_ns.clone();
    if wall.end <= wall.start {
        return Err(Invalid::Wall);
    }
    let work = Work {
        capacity: 1,
        count: 1,
        bytes: 0,
    };
    let (mut decls, mut recs) = (Vec::new(), Vec::new());
    let mut next_id = 0u64;

    if plan.expected_rounds > 0 {
        // Declarations come strictly from the pre-launch static plan, never observed events.
        let static_steps = run.router_plan.as_deref().ok_or(Invalid::Missing(0))?;
        let mut plan_entries: Vec<(&'static str, u64)> = Vec::with_capacity(static_steps.len() + 1);
        plan_entries.push(("graph", 0));
        let (mut exp_round, mut interpret, mut terminal) = (0u32, false, false);
        for (phase, index) in static_steps {
            let op = match phase.as_str() {
                "round" if *index == u64::from(exp_round) => {
                    exp_round += 1;
                    "round"
                }
                "interpret" => {
                    interpret = true;
                    "interpret"
                }
                "terminal" => {
                    terminal = true;
                    "terminal"
                }
                "grind" => "grind",
                _ => return Err(Invalid::Order(plan_entries.len() as u64)),
            };
            plan_entries.push((op, *index));
        }
        if exp_round != plan.expected_rounds || !interpret || !terminal {
            return Err(Invalid::Missing(plan_entries.len() as u64));
        }

        let mut key_by_step = BTreeMap::<(&'static str, u64, u32), Key<'a>>::new();
        let mut occ = BTreeMap::<&'static str, u32>::new();
        for (i, &(op, index)) in plan_entries.iter().enumerate() {
            let id = next_id;
            next_id += 1;
            let (predicted_ms, guards) = plan.router_budget(op, index).ok_or(Invalid::Order(id))?;
            let o = *occ.entry(op).and_modify(|n| *n += 1).or_insert(0);
            let key = Key {
                clock: Clock::DeviceStream(0),
                invocation: 1,
                node: id,
                part: 0,
                group: "router_cycles",
                operation: op,
                occurrence: o,
                oracle: 1,
                completion: id,
            };
            let _ = key_by_step.insert((op, index, o), key);
            decls.push(Declaration {
                key,
                parent: (i != 0).then_some(0),
                work: Some(work),
                predicted_ms,
                guards,
            });
        }

        let mut obs_occ = BTreeMap::<&str, u32>::new();
        for t in &run.router_timings {
            let o = *obs_occ
                .entry(t.phase.as_str())
                .and_modify(|n| *n += 1)
                .or_insert(0);
            let key = *key_by_step
                .get(&(t.phase.as_str(), t.index, o))
                .ok_or(Invalid::Unknown(next_id))?;
            let s = t.start_ns.ok_or(Invalid::Interval(key.completion))?;
            let e = t.end_ns.ok_or(Invalid::Interval(key.completion))?;
            recs.push(Receipt {
                session,
                key,
                measurement: Some(Measurement {
                    ns: s..e,
                    work,
                    trials: 0,
                    cache_hits: 0,
                    fences: 0,
                    device_peaks: None,
                }),
            });
        }
    }

    // Host and certificate-worker declarations come strictly from the pre-run static plan.
    let main_thread = run
        .spans
        .iter()
        .find(|s| Some(s.seq) == run.root)
        .map_or(0, |s| s.thread_id);
    let worker_thread = run
        .spans
        .iter()
        .find(|s| s.parent.is_none() && s.name == WORKER_SPAN)
        .map_or_else(|| main_thread.saturating_add(1), |s| s.thread_id);
    let mut host_key = BTreeMap::<(&'static str, bool, u32), Key<'a>>::new();
    let mut decl_occ = BTreeMap::<(&'static str, bool), u32>::new();
    for &(stage, is_worker) in &plan.expected_host_stages {
        let id = next_id;
        next_id += 1;
        let o = *decl_occ
            .entry((stage, is_worker))
            .and_modify(|n| *n += 1)
            .or_insert(0);
        let key = Key {
            clock: Clock::HostThread(if is_worker {
                worker_thread
            } else {
                main_thread
            }),
            invocation: 1,
            node: id,
            part: 0,
            group: if is_worker { "worker" } else { "host" },
            operation: stage,
            occurrence: o,
            oracle: 0,
            completion: id,
        };
        let _ = host_key.insert((stage, is_worker, o), key);
        decls.push(Declaration {
            key,
            parent: None,
            work: Some(work),
            predicted_ms: plan.host_stage_ms,
            guards: &[],
        });
    }

    let mut observed: Vec<_> = run
        .spans
        .iter()
        .filter_map(|s| {
            if run.root.is_some() && s.parent == run.root && s.name != "continuation.genesis" {
                Some((s, false))
            } else if s.parent.is_none() && s.name == WORKER_SPAN {
                Some((s, true))
            } else {
                None
            }
        })
        .collect();
    observed.sort_by_key(|(s, is_worker)| (*is_worker, s.start_ns, s.seq));
    let mut obs_host_occ = BTreeMap::<(&'static str, bool), u32>::new();
    for (s, is_worker) in observed {
        let o = *obs_host_occ
            .entry((s.name, is_worker))
            .and_modify(|n| *n += 1)
            .or_insert(0);
        let key = *host_key
            .get(&(s.name, is_worker, o))
            .ok_or(Invalid::Unknown(next_id))?;
        recs.push(Receipt {
            session,
            key,
            measurement: Some(Measurement {
                ns: s.start_ns..s.end_ns,
                work,
                trials: 0,
                cache_hits: 0,
                fences: s.waits,
                device_peaks: None,
            }),
        });
    }
    emit_exclusive_receipts(session, wall, &decls, &recs, chunk_wall_ns, vram)
}
