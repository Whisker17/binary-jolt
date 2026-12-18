use std::collections::{BTreeMap, BTreeSet};

use binary_jolt_arith::Configuration;
use binary_jolt_cuda::device::telemetry::ProofExecution;
use binary_jolt_cuda::device::whir::LEVEL_ZERO_CHALLENGE_FOLD;
use binary_jolt_cuda::{
    DeviceTelemetry, DeviceWork, MemoryTelemetry, MemoryWork, OuterDecline, StageTelemetry,
};
use binary_jolt_verifier::commitment::StaticGeometry;
use binary_jolt_verifier::whir::params::Schedule;
use serde_json::{json, Value};

use super::timing::{process_usage, stats, Run, SpanRecord, Stat};
use super::workload::{Case, Target};
use super::{mib, Failure, GIB};

mod fallbacks;
pub(super) mod receipts;
#[cfg(test)]
mod tests;

use fallbacks::launch_free;
pub(super) use fallbacks::FallbackSummary;

const WHIR_OPEN_MAX_NON_GRIND_LAUNCHES: u64 = 115;
const WHIR_OPEN_MAX_TOTAL_LAUNCHES: u64 = 256;
const WHIR_OPEN_MAX_D2H_BYTES: u64 = 64 << 20;
/// A join keeps its trace prefix, joined oracle and tail on the device
/// (`binary_jolt_pcs::levels::JoinedLevels`), so it reads back no more than
/// a two-recursion opening.
const WHIR_OPEN_COMMITTED_JOIN_MAX_D2H_BYTES: u64 = 64 << 20;
const WHIR_OPEN_GRIND: &str = "cuda.whir.open.grind";
const IMAGE_T26_TARGET_MS: f64 = 3.0;
const IMAGE_T26_INTERIM_MS: f64 = 10.0;
/// The largest share of a proof's wall time its top-level spans may miss.
pub(super) const MAX_GAP_PCT: f64 = 5.0;
const WITNESS_PAYLOAD: &str = "bitz.witness.payload";
const WITNESS_METADATA: &str = "bitz.witness.metadata";
const INTEGER_DEVICE_STAGES: [&str; 4] = [
    "bitz.witness",
    "bitz.arithmetic",
    "bitz.auxiliary_commit",
    "rv64i.integer.open",
];
const REDUCE_CYCLES: &str = "rv64i.reduce.cycles";
const REDUCE_CYCLES_COMPOSITE: &str = "cuda.reduce_cycles.composite";
const REDUCE_CYCLES_CPU: &str = "cuda.reduce_cycles.cpu";
const SHEET_FOLD: &str = "rv64i.sheet_fold";
pub(super) const ROUTER_SLOTS: &str = "rv64i.router.slots";
pub(super) const ROUTER_CYCLES: &str = "rv64i.router.cycles";

/// The report's kind for stage `name`: device compute, a host-device copy, a
/// mix of host work and copies, a stage that mixes device compute with host
/// work and copies, or host-only work. `memory` records the batches that
/// executed on the device.
fn kind(
    name: &str,
    memory: MemoryWork,
    stage_on_device: bool,
    reduce_on_device: bool,
    integer_on_device: bool,
) -> &'static str {
    match name {
        "rv64i.memory.read" | "cuda.memory.read" if memory.read != 0 => "mixed",
        "rv64i.memory.image" | "cuda.memory.image" if memory.image != 0 => "mixed",
        "rv64i.memory.value" | "cuda.memory.value" if memory.value != 0 => "mixed",
        "rv64i.memory.bytecode" | "cuda.memory.bytecode" if memory.bytecode != 0 => "mixed",
        ROUTER_SLOTS | ROUTER_CYCLES | "rv64i.spartan.outer" | WITNESS_PAYLOAD
            if stage_on_device =>
        {
            "compute"
        }
        WITNESS_METADATA if stage_on_device => "transfer",
        name if integer_on_device && INTEGER_DEVICE_STAGES.contains(&name) => "mixed",
        REDUCE_CYCLES if reduce_on_device => "mixed",
        "cuda.ingress" | "cuda.outer.upload" | "cuda.router_cycles.hosted_upload" => "transfer",
        "cuda.whir.open.host_fold"
        | "cuda.outer.replay"
        | "cuda.router_cycles.prepare"
        | "cuda.router_cycles.schedule_upload"
        | "cuda.router_cycles.host_endpoints"
        | "cuda.reduce_cycles.prepare" => "hybrid",
        "cuda.reduce_cycles.host_prepare"
        | "cuda.reduce_cycles.family_program"
        | "cuda.reduce_cycles.replay"
        | "cuda.router_cycles.host_admission"
        | "cuda.router_cycles.host_setup"
        | "cuda.router_cycles.graph_submit"
        | "cuda.router_cycles.receipt"
        | "cuda.router_cycles.host_replay"
        | REDUCE_CYCLES_CPU => "host",
        "cuda.router_cycles.d2h" | "cuda.router_cycles.hosted_d2h" => "transfer",
        "rv64i.advice.commit"
        | "rv64i.advice.reduction"
        | "rv64i.advice.opening"
        | "continuation.snapshot.total"
        | "continuation.certificate.open"
        | "continuation.snapshot_columns.initial"
        | "continuation.snapshot_columns.final" => "mixed",
        "cuda.memory.bytecode.record_check" => "compute",
        "rv64i.commit" | "rv64i.open" | REDUCE_CYCLES_COMPOSITE => "compute",
        name if name.starts_with("cuda.memory.") => match name.rsplit('.').next() {
            Some("upload") => "transfer",
            Some("replay") => "hybrid",
            Some("columns") => "mixed",
            Some("run") => "compute",
            _ => "host",
        },
        name if name.starts_with("cuda.") => "compute",
        _ => "host",
    }
}

/// The process's peak resident set in MiB.
pub(super) fn peak_rss_mib() -> Option<f64> {
    let usage = process_usage()?;
    let max = u64::try_from(usage.ru_maxrss).ok()?;
    // macOS reports bytes; Linux reports KiB.
    let bytes = if cfg!(target_os = "macos") {
        max
    } else {
        max * 1024
    };
    Some(mib(bytes))
}

/// `graph_nodes`, here and in the stage records, counts captured launcher calls
/// rather than CUDA graph nodes (see [`DeviceTelemetry::graph_nodes`]).
fn telemetry_json(telemetry: DeviceTelemetry) -> Value {
    json!({
        "launches": telemetry.launches,
        "graph_nodes": telemetry.graph_nodes,
        "h2d_bytes": telemetry.h2d_bytes,
        "d2h_bytes": telemetry.d2h_bytes,
        "h2d_mib": mib(telemetry.h2d_bytes),
        "d2h_mib": mib(telemetry.d2h_bytes),
    })
}

pub(super) fn execution_json(proof: &ProofExecution) -> Value {
    let events: Vec<_> = proof
        .events
        .iter()
        .map(|event| {
            let mut row = json!({
                "stage": format!("{:?}", event.stage),
                "producer": format!("{:?}", event.producer),
                "attempted": format!("{:?}", event.attempted),
                "phase": format!("{:?}", event.phase),
                "outcome": format!("{:?}", event.outcome),
                "error": event.error,
                "exclusive": telemetry_json(event.traffic),
                "waits": event.waits,
            });
            if let Some(ns) = &event.ns {
                row["ns"] = json!([ns.start, ns.end]);
            }
            row
        })
        .collect();
    json!({
        "session": proof.session,
        "proof": proof.proof,
        "scope": proof.scope.map(|scope| format!("{scope:?}")),
        "cut": proof.cut,
        "integer": proof.integer,
        "image": proof.image,
        "diagnostic": proof.diagnostic,
        "events": events,
    })
}

fn reduce_on_device(stats: &BTreeMap<(&'static str, bool), Stat>) -> bool {
    stats.iter().any(|(&(name, _), stat)| {
        name == REDUCE_CYCLES_COMPOSITE
            && stat.telemetry.launches > 0
            && stat.telemetry.graph_nodes > 0
    })
}

pub(super) fn stage_records(
    base: &Value,
    cpu_stats: &BTreeMap<(&'static str, bool), Stat>,
    gpu_stats: &BTreeMap<(&'static str, bool), Stat>,
    memory: MemoryWork,
    integer_on_device: bool,
    stage_work: impl Fn(&str) -> Option<usize>,
) -> Vec<Value> {
    let reduce_on_device = reduce_on_device(gpu_stats);
    let keys: BTreeSet<_> = cpu_stats.keys().chain(gpu_stats.keys()).collect();
    let mut records = Vec::new();
    for &(name, top) in keys {
        let cpu = cpu_stats.get(&(name, top));
        let gpu = gpu_stats.get(&(name, top));
        let on_device = match name {
            WITNESS_PAYLOAD => gpu.map(|stat| stat.telemetry.launches > 0),
            WITNESS_METADATA => gpu.map(|stat| stat.telemetry.h2d_bytes > 0),
            _ => stage_work(name).map(|work| work > 0),
        };
        let kind = kind(
            name,
            memory,
            on_device.unwrap_or(false),
            reduce_on_device,
            integer_on_device,
        );
        let mut record = base.clone();
        record["stage"] = json!(name);
        record["kind"] = json!(kind);
        record["top_level"] = json!(top);
        record["cpu_ms"] = json!(cpu.map(|stat| stat.ms));
        record["gpu_ms"] = json!(gpu.map(|stat| stat.ms));
        record["count"] = json!(gpu.or(cpu).map(|stat| stat.count));
        for (key, stat) in [("cpu_process", cpu), ("gpu_process", gpu)] {
            if let Some(usage) = stat.and_then(|s| s.bridge) {
                record[key] = json!({
                    "minor_faults": usage.minor_faults,
                    "user_ms": usage.user_ms,
                    "system_ms": usage.system_ms,
                });
            }
        }
        if let Some(device) = on_device {
            record["route"] = json!(if device { "device" } else { "cpu" });
        }
        if let Some(gpu) = gpu {
            let telemetry = gpu.telemetry;
            record["exclusive"] = telemetry_json(gpu.exclusive);
            record["waits"] = json!(gpu.waits);
            record["launches"] = json!(telemetry.launches);
            record["graph_nodes"] = json!(telemetry.graph_nodes);
            record["h2d_mib"] = json!(mib(telemetry.h2d_bytes));
            record["d2h_mib"] = json!(mib(telemetry.d2h_bytes));
            if kind == "transfer" && gpu.ms > 0.0 {
                let bytes = telemetry.h2d_bytes.saturating_add(telemetry.d2h_bytes);
                record["gib_per_s"] = json!(bytes as f64 / GIB / (gpu.ms / 1e3));
            }
        }
        records.push(record);
    }
    records
}

/// A GPU run with the session's override counts and telemetry.
pub(super) struct DeviceRun {
    pub(super) run: Run,
    pub(super) execution: ProofExecution,
    pub(super) work: DeviceWork,
    pub(super) outer_decline: Option<OuterDecline>,
    pub(super) resident_outer: usize,
    pub(super) retain_trace_codeword: bool,
    pub(super) opening_rounds: OpeningRounds,
    pub(super) stages: StageTelemetry,
    pub(super) memory: MemoryWork,
    pub(super) memory_fallbacks: MemoryWork,
    pub(super) memory_stages: MemoryTelemetry,
    pub(super) router_slots: usize,
    pub(super) router_cycles: usize,
    pub(super) reduce_cycles: usize,
    pub(super) bitz: usize,
    pub(super) expansions: usize,
    pub(super) expand_telemetry: DeviceTelemetry,
}

impl DeviceRun {
    // Each session proves one committed program, including the image batch.
    fn required_work(&self, case: &Case) -> impl Iterator<Item = (&'static str, usize)> {
        [
            ("ingress", true, self.work.ingress),
            ("commits", true, self.work.commits),
            ("openings", true, self.work.openings),
            ("outer", true, self.work.outer),
            ("resident_outer", true, self.resident_outer),
            ("expansions", true, self.expansions),
            ("router_slots", true, self.router_slots),
            ("router_cycles", true, self.router_cycles),
            ("reduce_cycles", true, self.reduce_cycles),
            ("bitz", case.device_records, self.bitz),
        ]
        .into_iter()
        .filter_map(|(stage, required, count)| required.then_some((stage, count)))
    }

    fn stage_work(&self, stage: &str) -> Option<usize> {
        match stage {
            "rv64i.spartan.outer" => Some(self.work.outer),
            ROUTER_SLOTS => Some(self.router_slots),
            ROUTER_CYCLES => Some(self.router_cycles),
            REDUCE_CYCLES => Some(self.reduce_cycles),
            _ => None,
        }
    }
}

fn check_auxiliary_opening(
    records: &[SpanRecord],
    expected: usize,
    label: &str,
    failures: &mut Vec<String>,
) {
    const AUX_OPEN: &str = "cuda.whir.auxiliary.open";
    const ENCODE: &str = "cuda.whir.open.regen_ntt";
    const FOLD: &str = "cuda.whir.open.fold_levels";
    const HOST_FOLD: &str = "cuda.whir.open.host_fold";

    let spans: BTreeMap<_, _> = records.iter().map(|span| (span.seq, span)).collect();
    let in_aux_open = |span: &SpanRecord| {
        std::iter::successors(Some(span.seq), |seq| {
            spans.get(seq).and_then(|span| span.parent)
        })
        .any(|seq| spans.get(&seq).is_some_and(|span| span.name == AUX_OPEN))
    };
    let (mut encoded, mut folded, mut host_fold) = (0, false, false);
    for span in records.iter().filter(|span| in_aux_open(span)) {
        match span.name {
            ENCODE => encoded += usize::from(span.telemetry.launches > 0),
            FOLD => folded |= span.telemetry.launches > 0,
            HOST_FOLD => host_fold = true,
            _ => {}
        }
    }
    if encoded != expected || (expected > 0 && (!folded || host_fold)) {
        failures.push(format!(
            "{label}: auxiliary WHIR encoded {encoded}/{expected} later levels on CUDA, \
             later device folds {folded}, host row fold {host_fold}"
        ));
    }
}

#[derive(Clone, Copy)]
pub(super) struct OpeningRounds {
    pub(super) trace: usize,
    pub(super) auxiliary: Option<AuxiliaryRounds>,
}

#[derive(Clone, Copy)]
pub(super) struct AuxiliaryRounds {
    pub(super) level_zero: usize,
    pub(super) later: usize,
}

pub(super) fn level_zero_rounds(schedule: &Schedule) -> Result<usize, Failure> {
    schedule
        .levels()
        .first()
        .map(|level| level.k)
        .ok_or_else(|| "WHIR opening is missing its level-zero schedule".into())
}

pub(super) fn check_static(
    run: &Run,
    geometry: StaticGeometry,
    cold: bool,
    label: &str,
    failures: &mut Vec<String>,
) -> Result<(), Failure> {
    let t = run.telemetry;
    let scheduled = Schedule::static_opening(geometry)?;
    let active = |name, expected| {
        let mut matches = run.spans.iter().filter(|span| span.name == name);
        match (expected, matches.next()) {
            (true, Some(span)) => span.telemetry.launches > 0 && matches.next().is_none(),
            (false, None) => true,
            _ => false,
        }
    };
    if t.static_rows_h2d
        != if cold {
            32_u64 << geometry.log_rows()
        } else {
            0
        }
        || t.whir_interleaves != 2 * u64::from(run.committed_join)
        || t.whir_fold_export_d2h != 0
        || t.auxiliary_rows_h2d != 0
        || !active("cuda.whir.static_bind", level_zero_rounds(&scheduled)? != 0)
        || !active("cuda.whir.static_gather", true)
        || !active("cuda.whir.static_commit", cold)
    {
        failures.push(format!(
            "{label}: unexpected resident static opening work {t:?}"
        ));
    }
    Ok(())
}

pub(super) fn whir_traffic(t: DeviceTelemetry) -> Value {
    json!({
        "static_rows_h2d_bytes":t.static_rows_h2d,
        "auxiliary_rows_h2d_bytes":t.auxiliary_rows_h2d,
        "query_d2h_bytes":t.whir_query_d2h,
        "terminal_message_d2h_bytes":t.whir_terminal_d2h,
        "fold_export_d2h_bytes":t.whir_fold_export_d2h,
        "join_interleaves":t.whir_interleaves,
        "query_waits":t.whir_query_waits,
        "scalar_windows":t.whir_scalar_windows,
        "level_zero_batched_rounds":t.whir_level_zero_rounds,
    })
}

fn check_whir_opening(
    spans: &[SpanRecord],
    stage: &str,
    rounds: usize,
    retain_codeword: bool,
    committed_join: bool,
    label: &str,
    failures: &mut Vec<String>,
) {
    let [opening] = spans
        .iter()
        .filter(|span| span.name == stage)
        .collect::<Vec<_>>()[..]
    else {
        failures.push(format!("{label}: expected exactly one {stage} span"));
        return;
    };
    let parents: BTreeMap<_, _> = spans.iter().map(|span| (span.seq, span.parent)).collect();
    let inside_opening = |span: &SpanRecord| {
        let mut parent = span.parent;
        while let Some(seq) = parent {
            if seq == opening.seq {
                return true;
            }
            parent = parents.get(&seq).copied().flatten();
        }
        false
    };
    let mut grind_launches: u64 = 0;
    let mut device_fold = false;
    let mut challenge_folds = 0_u64;
    let mut batch = None;
    let mut host_fold = false;
    let mut retained = 0;
    let mut regenerated = false;
    for span in spans.iter().filter(|span| inside_opening(span)) {
        let launched = span.telemetry.launches > 0;
        match span.name {
            WHIR_OPEN_GRIND => {
                grind_launches += span.telemetry.launches;
                if launch_free(span) {
                    failures.push(format!(
                        "{label}: {stage} {} took {:.3} ms with no device launches",
                        span.name, span.ms
                    ));
                }
            }
            "cuda.whir.open.fold" => device_fold |= launched,
            "cuda.whir.open.level_zero_batch" => {
                let scheduled = span.telemetry.whir_level_zero_rounds;
                if scheduled == 0
                    || batch.replace(scheduled).is_some()
                    || span.telemetry.launches != 1
                {
                    failures.push(format!(
                        "{label}: {stage} expected one level-zero batch with one launch"
                    ));
                }
            }
            LEVEL_ZERO_CHALLENGE_FOLD if span.telemetry.launches == 1 => challenge_folds += 1,
            LEVEL_ZERO_CHALLENGE_FOLD => failures.push(format!(
                "{label}: {stage} challenge fold submitted {} launches, expected one",
                span.telemetry.launches
            )),
            "cuda.whir.open.host_fold" => host_fold = true,
            "cuda.whir.open.retained_level_zero" if launched => retained += 1,
            "cuda.whir.open.regen" => regenerated = true,
            _ => {}
        }
    }
    let submitted = opening.telemetry.launches;
    let non_grind = submitted.saturating_sub(grind_launches);
    if !(1..=WHIR_OPEN_MAX_NON_GRIND_LAUNCHES).contains(&non_grind) {
        failures.push(format!(
            "{label}: {stage} submitted {non_grind} non-grind launches, expected 1..={WHIR_OPEN_MAX_NON_GRIND_LAUNCHES}"
        ));
    }
    if submitted > WHIR_OPEN_MAX_TOTAL_LAUNCHES {
        failures.push(format!(
            "{label}: {stage} submitted {submitted} total launches ({grind_launches} grind), limit {WHIR_OPEN_MAX_TOTAL_LAUNCHES}"
        ));
    }
    let d2h = opening.telemetry.d2h_bytes;
    let d2h_limit = if committed_join {
        WHIR_OPEN_COMMITTED_JOIN_MAX_D2H_BYTES
    } else {
        WHIR_OPEN_MAX_D2H_BYTES
    };
    if d2h > d2h_limit {
        failures.push(format!(
            "{label}: {stage} copied {d2h} B D2H, limit {d2h_limit} B"
        ));
    }
    if !device_fold || host_fold {
        failures.push(format!(
            "{label}: {stage} fold used device={device_fold}, host={host_fold}"
        ));
    }
    if let Some(scheduled) = batch {
        if challenge_folds != 0 {
            failures.push(format!(
                "{label}: {stage} submitted both a batch and individual challenge folds"
            ));
        }
        challenge_folds += scheduled;
    }
    let waits = opening.telemetry.whir_query_waits;
    if waits != 1 {
        failures.push(format!(
            "{label}: {stage} waited {waits} times for queries, expected one"
        ));
    }
    if challenge_folds != rounds as u64 {
        failures.push(format!(
            "{label}: {stage} submitted {challenge_folds} of {rounds} scheduled level-zero challenge folds"
        ));
    }
    if retain_codeword && (retained != 1 || regenerated) {
        failures.push(format!(
            "{label}: {stage} retained gathers={retained}, regenerated={regenerated}"
        ));
    }
}

pub(super) fn check_resident_producers(
    spans: &[SpanRecord],
    populated: bool,
    label: &str,
    failures: &mut Vec<String>,
) {
    let distinct = |name: &str| {
        let mut matching = spans.iter().filter(|span| span.name == name);
        matching.next().filter(|_| matching.next().is_none())
    };
    let status = distinct("cuda.outer.resident.status");
    let upload = distinct("cuda.outer.resident.upload");
    let resident = distinct("cuda.outer.resident");
    let valid = match (resident, upload, status) {
        (Some(all), Some(input), Some(receipt)) => {
            input.parent == Some(all.seq)
                && receipt.parent == Some(all.seq)
                && receipt.telemetry.d2h_bytes == 16
                && receipt.telemetry.h2d_bytes == 0
                && all.telemetry.launches > 0
                && all.telemetry.d2h_bytes == 16
                && input.telemetry.d2h_bytes == 0
                && all.telemetry.h2d_bytes == input.telemetry.h2d_bytes
        }
        _ => false,
    };
    if !valid
        || spans.iter().any(|span| {
            matches!(
                span.name,
                "cuda.outer.split" | "cuda.outer.resident.patches"
            )
        })
    {
        failures.push(format!(
            "{label}: expected resident outer with only a 16-byte status readback"
        ));
    }
    if populated {
        if !distinct(WITNESS_PAYLOAD).is_some_and(|span| {
            span.telemetry.launches > 0
                && span.telemetry.h2d_bytes == 0
                && span.telemetry.d2h_bytes == 0
        }) {
            failures.push(format!(
                "{label}: expected one resident bitz.witness.payload with zero transfers"
            ));
        }
    } else if spans.iter().any(|span| {
        matches!(
            span.name,
            "bitz.witness" | WITNESS_PAYLOAD | "cuda.memory.bytecode.record_check"
        ) || (span.name.starts_with("bitz.") && span.telemetry != DeviceTelemetry::default())
    }) {
        failures.push(format!(
            "{label}: unexpected BitZ execution without records"
        ));
    }
}

/// The records of one `(case, warm)` group: one per `(span name, top-level)`
/// pair in either run, and `prove_total`.
pub(super) fn group_records(
    case: &Case,
    warm: bool,
    cpu: &Run,
    (target, gpu): (Target, Option<&DeviceRun>),
    planned_mib: f64,
    failures: &mut Vec<String>,
    fallback_summary: &mut FallbackSummary,
) -> Vec<Value> {
    let label = format!("{} {}", case.label(), if warm { "warm" } else { "cold" });
    let (cpu_stats, cpu_gap) = stats(cpu);
    let (gpu_stats, gpu_gap) = gpu.map_or((BTreeMap::new(), None), |device| {
        let (stats, gap) = stats(&device.run);
        (stats, Some(gap))
    });
    let rss = peak_rss_mib();
    let memory = gpu.map_or_else(MemoryWork::default, |device| device.memory);
    let integer_on_device = case.device_records && gpu.is_some();
    let base = json!({
        "workload": case.workload,
        "config": case.config,
        "log_t": case.log_t,
        "warm": warm,
        "planned_vram_mib": planned_mib,
        "measured_vram_mib": null,
        "peak_rss_mib": rss,
    });
    let mut records = stage_records(
        &base,
        &cpu_stats,
        &gpu_stats,
        memory,
        integer_on_device,
        |name| gpu.and_then(|device| device.stage_work(name)),
    );
    let mut total = base;
    total["stage"] = json!("prove_total");
    total["kind"] = json!("total");
    total["top_level"] = json!(false);
    total["cpu_ms"] = json!(cpu.total_ms);
    total["cpu_unaccounted_gap_pct"] = json!(cpu_gap);
    match target {
        Target::Cuda => {
            total["target"] = json!("cuda");
            if gpu.is_none() {
                failures.push(format!("{label}: missing positive GPU proof comparison"));
            }
        }
        Target::CpuOnly => total["target"] = json!("cpu_only"),
        Target::Refused(miss) => {
            total["target"] = json!("capability_refusal");
            total["refusal"] = json!(format!("{miss:?}"));
            total["device_telemetry"] = telemetry_json(cpu.telemetry);
            total["planned_vram_mib"] = Value::Null;
        }
    }
    if target != Target::Cuda && (gpu.is_some() || cpu.telemetry != DeviceTelemetry::default()) {
        failures.push(format!("{label}: unexpected device work on {target:?}"));
    }
    if let Some(device) = gpu {
        let proof = &device.execution;
        total["execution"] = execution_json(proof);
        if proof.scope.is_none()
            || proof.cut.is_some()
            || !proof.image
            || proof.integer != case.device_records
            || !proof.complete()
        {
            failures.push(format!("{label}: incomplete or mismatched proof execution"));
        }
        check_resident_producers(&device.run.spans, case.device_records, &label, failures);
        if !case.device_records && device.bitz != 0 {
            failures.push(format!(
                "{label}: unexpected device BitZ completion without records"
            ));
        }
        total["cpu_fallbacks"] = fallback_summary.record(case, cpu, device, &label, failures);
        let gap = gpu_gap.unwrap_or(100.0);
        total["gpu_ms"] = json!(device.run.total_ms);
        total["unaccounted_gap_pct"] = json!(gap);
        total["whir"] = whir_traffic(device.run.telemetry);
        total["launches"] = json!(device.run.telemetry.launches);
        total["graph_nodes"] = json!(device.run.telemetry.graph_nodes);
        total["h2d_mib"] = json!(mib(device.run.telemetry.h2d_bytes));
        total["d2h_mib"] = json!(mib(device.run.telemetry.d2h_bytes));
        let work = device.work;
        total["device_work"] = json!({
            "ingress": work.ingress,
            "commits": work.commits,
            "openings": work.openings,
            "outer": work.outer,
            "router_slots": device.router_slots,
            "router_cycles": device.router_cycles,
            "reduce_cycles": device.reduce_cycles,
            "bitz": device.bitz,
            "resident_outer": device.resident_outer,
            "expansions": device.expansions,
        });
        let stages = device.stages;
        let fallback = device.memory_fallbacks;
        let memory_stages = device.memory_stages;
        total["override_telemetry"] = json!({
            "ingress": telemetry_json(stages.ingress),
            "expand": telemetry_json(device.expand_telemetry),
            "commit": telemetry_json(stages.commit),
            "open": telemetry_json(stages.open),
            "outer": telemetry_json(stages.outer),
            "router_slots": telemetry_json(stages.router_slots),
            "router_cycles": telemetry_json(stages.router_cycles),
            "memory_read": telemetry_json(memory_stages.read),
            "memory_image": telemetry_json(memory_stages.image),
            "memory_value": telemetry_json(memory_stages.value),
            "memory_bytecode": telemetry_json(memory_stages.bytecode),
        });
        total["memory_work"] = json!({
            "read": memory.read,
            "image": memory.image,
            "value": memory.value,
            "bytecode": memory.bytecode,
        });
        total["memory_fallbacks"] = json!({
            "read": fallback.read,
            "image": fallback.image,
            "value": fallback.value,
            "bytecode": fallback.bytecode,
        });
        let equal = !cpu.bytes.is_empty() && device.run.bytes == cpu.bytes;
        total["proof_bytes_equal"] = json!(equal);
        total["retain_trace_codeword"] = json!(device.retain_trace_codeword);
        if !equal {
            failures.push(format!("{label}: GPU proof bytes differ from the CPU's"));
        }
        for (stage, executed) in device.required_work(case) {
            total["stage_work"][stage] = json!({ "planned": 1, "executed": executed });
            if executed != 1 {
                failures.push(format!(
                    "{label}: planned one device run of {stage}, got {executed}"
                ));
            }
        }
        if let Some(OuterDecline::HostedMembers) = device.outer_decline {
            total["outer_decline"] = json!("hosted_members");
            failures.push(format!(
                "{label}: hosted members required a CPU outer batch"
            ));
        }
        if stages.ingress.h2d_bytes == 0 {
            failures.push(format!("{label}: ingress uploaded no trace rows"));
        }
        for (name, telemetry) in [
            ("expand", device.expand_telemetry),
            ("commit", stages.commit),
            ("spartan.outer", stages.outer),
            ("open", stages.open),
        ] {
            if telemetry.launches == 0 {
                failures.push(format!("{label}: {name} submitted no device work"));
            }
        }
        let completed = |stage: &str| {
            device
                .run
                .spans
                .iter()
                .filter(|span| {
                    span.name == stage
                        && (span.telemetry.launches > 0 || span.telemetry.graph_nodes > 0)
                })
                .count()
        };
        check_whir_opening(
            &device.run.spans,
            "rv64i.open",
            device.opening_rounds.trace,
            device.retain_trace_codeword,
            device.run.committed_join,
            &label,
            failures,
        );
        let cpu_auxiliary = cpu_stats
            .keys()
            .any(|(name, _)| *name == "bitz.auxiliary_commit");
        if cpu_auxiliary != device.opening_rounds.auxiliary.is_some() {
            failures.push(format!(
                "{label}: auxiliary opening schedule disagrees with CPU proof"
            ));
        }
        if let Some(rounds) = device.opening_rounds.auxiliary {
            for stage in ["bitz.auxiliary_commit", "rv64i.integer.open"] {
                let executed = completed(stage);
                total["stage_work"][stage] = json!({ "planned": 1, "executed": executed });
                if executed != 1 {
                    failures.push(format!(
                        "{label}: planned one device run of {stage}, got {executed}"
                    ));
                }
            }
            check_whir_opening(
                &device.run.spans,
                "cuda.whir.auxiliary.open",
                rounds.level_zero,
                true,
                false,
                &label,
                failures,
            );
            check_auxiliary_opening(&device.run.spans, rounds.later, &label, failures);
        }
        for (batch, device_calls, cpu_calls, telemetry) in [
            ("read", memory.read, fallback.read, memory_stages.read),
            ("image", memory.image, fallback.image, memory_stages.image),
            ("value", memory.value, fallback.value, memory_stages.value),
            (
                "bytecode",
                memory.bytecode,
                fallback.bytecode,
                memory_stages.bytecode,
            ),
        ] {
            let expected = (1, 0);
            total["stage_work"][format!("memory.{batch}")] =
                json!({ "planned": expected.0, "executed": device_calls });
            if (device_calls, cpu_calls) != expected || (telemetry.launches > 0) != (expected.0 > 0)
            {
                failures.push(format!(
                    "{label}: memory.{batch} expected {} device and {} CPU calls, got \
                     {device_calls} device calls, {cpu_calls} CPU calls and {} launches",
                    expected.0, expected.1, telemetry.launches
                ));
            }
        }
        if case.device_records {
            let stage = "cuda.memory.bytecode.record_check";
            let executed = completed(stage);
            total["stage_work"][stage] = json!({ "planned": 1, "executed": executed });
            if executed != 1 {
                failures.push(format!(
                    "{label}: planned one device run of {stage}, got {executed}"
                ));
            }
        }
        if warm && case.configuration == Configuration::RV64I && case.log_t == 26 {
            let image = device
                .run
                .spans
                .iter()
                .find(|span| span.name == "cuda.memory.image");
            match image {
                Some(span) => {
                    total["memory_image_timing"] = json!({
                        "stage": span.name,
                        "gpu_ms": span.ms,
                        "target_ms": IMAGE_T26_TARGET_MS,
                        "target_met": span.ms <= IMAGE_T26_TARGET_MS,
                        "interim_ceiling_ms": IMAGE_T26_INTERIM_MS,
                    });
                    if span.ms > IMAGE_T26_INTERIM_MS {
                        failures.push(format!(
                            "{label}: {} {:.3} ms exceeds interim ceiling of {IMAGE_T26_INTERIM_MS:.1} ms",
                            span.name, span.ms
                        ));
                    }
                }
                None => failures.push(format!("{label}: missing cuda.memory.image span")),
            }
        }
        for (stage, work, telemetry) in [
            (ROUTER_SLOTS, device.router_slots, stages.router_slots),
            (ROUTER_CYCLES, device.router_cycles, stages.router_cycles),
        ] {
            let cpu_span = format!("{stage}.cpu");
            let cpu_run = device.run.spans.iter().any(|span| span.name == cpu_span);
            if work != 1 || telemetry.launches == 0 || cpu_run {
                failures.push(format!(
                        "{label}: {stage} required one device batch, got {work} with {} submissions and CPU span {cpu_run}",
                        telemetry.launches
                    ));
            }
        }
        if case.device_records {
            for (stage, planned) in [
                ("bitz.arithmetic", 1),
                ("bitz.witness", 1),
                ("bitz.sparse.finish", cpu.sparse_members),
            ] {
                let executed = completed(stage);
                total["stage_work"][stage] = json!({ "planned": planned, "executed": executed });
                if executed != planned {
                    failures.push(format!(
                        "{label}: planned {planned} device runs of {stage}, got {executed}"
                    ));
                }
            }
        }
        if !reduce_on_device(&gpu_stats)
            || !gpu_stats
                .iter()
                .any(|(&(name, _), stat)| name == REDUCE_CYCLES && stat.telemetry.launches > 0)
        {
            failures.push(format!("{label}: {REDUCE_CYCLES} launched no GPU work"));
        }
        if gpu_stats.keys().any(|&(name, _)| name == REDUCE_CYCLES_CPU) {
            failures.push(format!("{label}: {REDUCE_CYCLES} fell back to the CPU"));
        }
        if [&cpu_stats, &gpu_stats]
            .into_iter()
            .any(|stats| !stats.keys().any(|&(name, _)| name == SHEET_FOLD))
        {
            failures.push(format!("{label}: missing paired {SHEET_FOLD} timings"));
        }
        if gap >= MAX_GAP_PCT {
            failures.push(format!(
                "{label}: top-level spans miss {gap:.1}% of the GPU proof"
            ));
        }
    }
    records.push(total);
    records
}

// keep: (b) the audit used to report both device witness producers as host work.
#[test]
fn witness_records_distinguish_compute_from_upload() {
    for (stage, launches, h2d_bytes, expected) in [
        ("bitz.witness.payload", 1, 0, "compute"),
        ("bitz.witness.metadata", 0, 16, "transfer"),
    ] {
        let mut stat = Stat::default();
        stat.telemetry.launches = launches;
        stat.telemetry.h2d_bytes = h2d_bytes;
        let records = stage_records(
            &json!({}),
            &BTreeMap::new(),
            &BTreeMap::from([((stage, false), stat)]),
            MemoryWork::default(),
            true,
            |_| None,
        );
        assert_eq!(records[0]["kind"], expected);
        assert_eq!(records[0]["route"], "device");
    }
}
