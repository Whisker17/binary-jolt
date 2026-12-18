use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_cuda::device::telemetry::ProofExecution;
use binary_jolt_cuda::CapabilityMiss;
use binary_jolt_prover::prover::CpuBackend;
use binary_jolt_verifier::commitment::StaticGeometry;
use binary_jolt_verifier::whir::params::Schedule;
use serde_json::json;

use super::{
    check_auxiliary_opening, check_resident_producers, check_static, check_whir_opening,
    group_records, level_zero_rounds, DeviceRun, DeviceTelemetry, DeviceWork, FallbackSummary,
    MemoryWork, OpeningRounds, LEVEL_ZERO_CHALLENGE_FOLD, WHIR_OPEN_GRIND,
};
use crate::timing::{prove_timed, trace_uses_committed_join, Recorder, Run, SpanRecord};
use crate::workload::{cases, workload_cases, Target};
use crate::workloads::Workload;
use crate::{workloads, Failure};

// keep: (b) trace WHIR launches cannot hide a CPU fallback during the auxiliary opening
#[test]
fn gpu_stage_audit_requires_auxiliary_later_level_launches() {
    let mut records = vec![
        span(0, None, "cuda.whir.open.regen_ntt", 7),
        span(1, None, "cuda.whir.auxiliary.open", 0),
        span(2, Some(1), "whir.site", 0),
        span(3, Some(2), "cuda.whir.open.fold_levels", 3),
    ];
    let mut failures = Vec::new();
    check_auxiliary_opening(&records, 1, "T26", &mut failures);
    assert_eq!(failures.len(), 1);
    failures.clear();
    records.push(span(4, Some(2), "cuda.whir.open.regen_ntt", 7));
    check_auxiliary_opening(&records, 1, "T26", &mut failures);
    assert!(failures.is_empty(), "{failures:?}");
    records.push(span(5, Some(1), "cuda.whir.open.host_fold", 0));
    check_auxiliary_opening(&records, 1, "T26", &mut failures);
    assert_eq!(failures.len(), 1);
}

fn span(seq: u64, parent: Option<u64>, name: &'static str, launches: u64) -> SpanRecord {
    SpanRecord {
        seq,
        parent,
        name,
        ms: 0.0,
        start_ns: 0,
        end_ns: 0,
        thread_id: 1,
        exclusive: DeviceTelemetry::default(),
        waits: 0,
        bridge: None,
        telemetry: DeviceTelemetry {
            launches,
            whir_query_waits: u64::from(matches!(name, "rv64i.open" | "cuda.whir.auxiliary.open")),
            ..DeviceTelemetry::default()
        },
    }
}

fn opening_failures(spans: &[SpanRecord], rounds: usize, committed_join: bool) -> Vec<String> {
    let mut failures = Vec::new();
    check_whir_opening(
        spans,
        "rv64i.open",
        rounds,
        false,
        committed_join,
        "fixture",
        &mut failures,
    );
    failures
}

// keep: (b) startup work cannot satisfy a scheduled WHIR challenge fold
#[test]
fn whir_open_requires_every_scheduled_challenge_fold() {
    let mut spans = vec![
        span(0, None, "rv64i.open", 4),
        span(1, Some(0), "cuda.whir.open.fold", 2),
        span(2, None, "cuda.whir.auxiliary.open", 1),
        span(3, Some(2), LEVEL_ZERO_CHALLENGE_FOLD, 1),
    ];
    let check = |spans: &[SpanRecord], rounds| opening_failures(spans, rounds, false);
    assert_eq!(check(&spans, 0), [] as [String; 0]);
    assert_eq!(check(&spans, 2).len(), 1);

    spans.push(span(4, Some(1), LEVEL_ZERO_CHALLENGE_FOLD, 1));
    assert_eq!(check(&spans, 0).len(), 1);
    assert_eq!(check(&spans, 2).len(), 1);

    spans.push(span(5, Some(1), LEVEL_ZERO_CHALLENGE_FOLD, 1));
    assert_eq!(check(&spans, 2), [] as [String; 0]);
}

// keep: (b) one scalar launch covers its entire window and one wait covers all query queues.
#[test]
fn batched_open_requires_one_launch_and_one_query_wait() {
    let mut spans = vec![
        span(0, None, "rv64i.open", 3),
        span(1, Some(0), "cuda.whir.open.fold", 2),
        span(2, Some(1), "cuda.whir.open.level_zero_batch", 1),
    ];
    spans[2].telemetry.whir_level_zero_rounds = 3;
    let check = |spans: &[SpanRecord]| opening_failures(spans, 3, false);
    assert_eq!(check(&spans), [] as [String; 0]);
    for count in [0, 2] {
        spans[0].telemetry.whir_query_waits = count;
        assert_eq!(check(&spans).len(), 1);
    }
    spans[0].telemetry.whir_query_waits = 1;
    spans[2].telemetry.launches = 2;
    assert_eq!(check(&spans).len(), 1);
    spans[2].telemetry.launches = 1;
    spans[2].telemetry.whir_level_zero_rounds = 2;
    assert_eq!(check(&spans).len(), 1);
    spans.push(span(3, Some(1), LEVEL_ZERO_CHALLENGE_FOLD, 1));
    assert_eq!(check(&spans).len(), 1);
}

// keep: (b) a second static upload or commitment must fail the warm proof audit.
#[test]
fn warm_static_work_excludes_upload_and_commit() -> Result<(), Failure> {
    let geometry = StaticGeometry::new(1, 2)?;
    let mut run = timed_run(vec![span(0, None, "cuda.whir.static_gather", 1)]);
    if level_zero_rounds(&Schedule::static_opening(geometry)?)? != 0 {
        run.spans.push(span(1, None, "cuda.whir.static_bind", 1));
    }
    let mut failures = Vec::new();
    check_static(&run, geometry, false, "warm", &mut failures)?;
    assert_eq!(failures, [] as [String; 0]);
    run.telemetry.static_rows_h2d = 32_u64 << geometry.log_rows();
    check_static(&run, geometry, false, "warm", &mut failures)?;
    assert_eq!(failures.len(), 1);
    run.spans.push(span(2, None, "cuda.whir.static_commit", 1));
    check_static(&run, geometry, true, "cold", &mut failures)?;
    assert_eq!(failures.len(), 1);
    run.telemetry.static_rows_h2d = 0;
    check_static(&run, geometry, false, "warm", &mut failures)?;
    assert_eq!(failures.len(), 2);
    Ok(())
}

// keep: (b) device folds cannot hide CPU grinding or excess WHIR launches
#[test]
fn whir_open_limits_non_grind_and_total_launches() {
    for (non_grind, grind, grind_ms, captured, expected) in [
        (102, 60, 0.0, 0, 0),
        (116, 60, 0.0, 0, 1),
        (102, 155, 0.0, 0, 1),
        (1, 0, 10.0, 0, 2),
        (1, 0, 0.0, 0, 2),
        (1, 0, 10.0, 1, 0),
    ] {
        let mut spans = [
            span(0, None, "rv64i.open", non_grind + grind),
            span(1, Some(0), "cuda.whir.open.fold", non_grind),
            span(2, Some(0), WHIR_OPEN_GRIND, grind / 2),
            span(3, Some(0), WHIR_OPEN_GRIND, grind - grind / 2),
            span(4, None, WHIR_OPEN_GRIND, 60),
        ];
        spans[2].ms = grind_ms;
        spans[2].telemetry.graph_nodes = captured;
        spans[3].telemetry.graph_nodes = captured;
        let failures = opening_failures(&spans, 0, false);
        assert_eq!(failures.len(), expected, "{failures:?}");
    }
}

// keep: (b) the Ethereum committed join keeps its level-zero folded polynomial on the device
#[test]
fn whir_open_holds_joins_to_the_opening_readback_budget() -> Result<(), Failure> {
    let statics = StaticGeometry::new(1, 24)?;
    assert!(!trace_uses_committed_join(20, Some(statics))?);
    let joined = trace_uses_committed_join(21, Some(statics))?;
    assert!(joined);
    let mut spans = [
        span(0, None, "rv64i.open", 1),
        span(1, Some(0), "cuda.whir.open.fold", 1),
    ];
    spans[0].telemetry.d2h_bytes = 64 << 20;
    assert_eq!(opening_failures(&spans, 0, joined), [] as [String; 0]);
    for bytes in [(64 << 20) + 1, 128 << 20] {
        spans[0].telemetry.d2h_bytes = bytes;
        assert_eq!(opening_failures(&spans, 0, joined).len(), 1);
    }
    Ok(())
}

// keep: (b) a verified Ethereum T18 opening uses the standard readback budget
#[test]
fn ethereum_t18_opening_rejects_join_sized_readback() -> Result<(), Failure> {
    let workload = Workload::Ethereum;
    let case = workload_cases(18)
        .find(|case| case.real == Some(workload))
        .ok_or("missing Ethereum audit case")?;
    let (fixture, _) = workloads::prepare(&case, workload)?;
    let run = prove_timed(&Recorder::default(), &fixture, &CpuBackend)?;
    let mut opening = span(0, None, "rv64i.open", 1);
    opening.telemetry.d2h_bytes = 128 << 20;
    let spans = [opening, span(1, Some(0), "cuda.whir.open.fold", 1)];
    let failures = opening_failures(&spans, 0, run.committed_join);
    assert_eq!(failures.len(), 1, "{failures:?}");
    Ok(())
}

fn timed_run(spans: Vec<SpanRecord>) -> Run {
    Run {
        bytes: Vec::new(),
        total_ms: 0.0,
        wall_ns: 0..0,
        telemetry: DeviceTelemetry::default(),
        spans,
        router_timings: Vec::new(),
        router_plan: None,
        root: None,
        sparse_members: 0,
        hosted_integer_records: true,
        committed_join: false,
    }
}

fn device_run(spans: Vec<SpanRecord>) -> DeviceRun {
    DeviceRun {
        run: timed_run(spans),
        execution: ProofExecution {
            session: 1,
            proof: 0,
            cut: None,
            scope: None,
            integer: true,
            image: true,
            diagnostic: false,
            events: Vec::new(),
        },
        work: DeviceWork {
            ingress: 1,
            commits: 1,
            openings: 1,
            outer: 1,
        },
        outer_decline: None,
        resident_outer: 1,
        retain_trace_codeword: false,
        opening_rounds: OpeningRounds {
            trace: 0,
            auxiliary: None,
        },
        stages: Default::default(),
        memory: Default::default(),
        memory_fallbacks: Default::default(),
        memory_stages: Default::default(),
        router_slots: 1,
        router_cycles: 1,
        reduce_cycles: 1,
        bitz: 1,
        expansions: 1,
        expand_telemetry: DeviceTelemetry::default(),
    }
}

// keep: (b) the smallest counting loop must reject CPU spans and duplicate or missing batches
#[test]
fn counting_loop_t18_requires_one_run_per_stage() -> Result<(), Failure> {
    let case = cases(18)
        .into_iter()
        .find(|case| case.workload == "counting_loop")
        .ok_or("missing counting loop")?;
    let mut device = device_run(vec![span(0, None, "cuda.unexpected.cpu", 0)]);
    device.expansions = 2;
    device.reduce_cycles = 0;
    let mut failures = Vec::new();
    let records = group_records(
        &case,
        false,
        &timed_run(Vec::new()),
        (Target::Cuda, Some(&device)),
        0.0,
        &mut failures,
        &mut FallbackSummary::default(),
    );
    let total = records.last().ok_or("missing proof total")?;
    assert_eq!(total["cpu_fallbacks"]["unexpected_span_count"], 1);
    assert_eq!(
        total["stage_work"]["expansions"],
        json!({"planned": 1, "executed": 2})
    );
    assert_eq!(
        total["stage_work"]["reduce_cycles"],
        json!({"planned": 1, "executed": 0})
    );
    for reason in [
        "CPU fallback in cuda.unexpected.cpu",
        "expansions, got 2",
        "reduce_cycles, got 0",
    ] {
        assert!(
            failures.iter().any(|error| error.contains(reason)),
            "{failures:?}"
        );
    }
    Ok(())
}

// keep: (b) a launch in a sibling or a short duration cannot conceal CPU execution
#[test]
fn reports_explicit_and_launch_free_fallback_spans() -> Result<(), Failure> {
    let case = cases(16).pop().ok_or("missing BitZ T16 case")?;
    let timed = |seq, name, ms, launches, graph_nodes| {
        let mut record = span(seq, None, name, launches);
        record.ms = ms;
        record.telemetry.graph_nodes = graph_nodes;
        record
    };
    let cpu = timed_run(vec![timed(0, "bitz.arithmetic", 90.0, 0, 0)]);
    let mut device = device_run(vec![
        timed(0, "cuda.memory.image.cpu", 0.2, 0, 0),
        timed(1, "bitz.witness", 10.0, 0, 0),
        timed(2, "bitz.witness", 11.0, 1, 0),
        timed(3, "mext.witness.committed_rows", 12.0, 0, 0),
        timed(4, "bitz.arithmetic", 25.0, 0, 4),
        timed(5, "rv64i.open", 9.999, 0, 0),
        timed(6, "cuda.trace.expand.build", 90.0, 0, 0),
        timed(7, "rv64i.family.router_cycles", 90.0, 0, 0),
        timed(8, "bitz.arithmetic", 16.0, 0, 0),
        timed(9, "rv64i.family.router_prefix", 27.0, 0, 0),
        timed(10, "cuda.whir.auxiliary.open", 10.0, 0, 0),
        timed(11, "rv64i.commit", 20.0, 1, 0),
        timed(12, WHIR_OPEN_GRIND, 10.0, 0, 0),
        timed(13, "cuda.memory.bytecode", 10.0, 0, 0),
        timed(14, "cuda.memory.bytecode.run", 10.0, 0, 0),
        timed(15, "cuda.memory.bytecode.record_check", 10.0, 0, 0),
    ]);
    device.run.spans[0].parent = Some(11);
    device.memory.bytecode = 1;
    let mut summary = FallbackSummary::default();
    let mut failures = Vec::new();
    let records = group_records(
        &case,
        false,
        &cpu,
        (Target::Cuda, Some(&device)),
        0.0,
        &mut failures,
        &mut summary,
    );
    let total = records.last().ok_or("missing proof total")?;
    assert_eq!(total["stage"], "prove_total");
    let evidence = &total["cpu_fallbacks"];
    assert_eq!(evidence["span_count"], 9);
    assert_eq!(
        evidence["spans"],
        json!([
            {"stage": "cuda.memory.image.cpu", "gpu_ms": 0.2, "reason": "cpu_span"},
            {"stage": "bitz.witness", "gpu_ms": 10.0, "reason": "no_launches"},
            {"stage": "rv64i.open", "gpu_ms": 9.999, "reason": "no_launches"},
            {"stage": "bitz.arithmetic", "gpu_ms": 16.0, "reason": "no_launches"},
            {"stage": "cuda.whir.auxiliary.open", "gpu_ms": 10.0, "reason": "no_launches"},
            {"stage": WHIR_OPEN_GRIND, "gpu_ms": 10.0, "reason": "no_launches"},
            {"stage": "cuda.memory.bytecode", "gpu_ms": 10.0, "reason": "no_launches"},
            {"stage": "cuda.memory.bytecode.run", "gpu_ms": 10.0, "reason": "no_launches"},
            {"stage": "cuda.memory.bytecode.record_check", "gpu_ms": 10.0, "reason": "no_launches"},
        ])
    );
    assert_eq!(evidence["host_preparation_span_count"], 3);
    assert_eq!(
        evidence["host_preparation_spans"],
        json!([
            {"stage": "mext.witness.committed_rows", "gpu_ms": 12.0},
            {"stage": "rv64i.family.router_cycles", "gpu_ms": 90.0},
            {"stage": "rv64i.family.router_prefix", "gpu_ms": 27.0},
        ])
    );
    let cpu_fallbacks = failures.iter().filter(|f| f.contains("CPU fallback in"));
    assert_eq!(cpu_fallbacks.count(), 9);
    let bytecode_gate = "memory.bytecode expected";
    assert!(failures
        .iter()
        .any(|failure| failure.contains(bytecode_gate)));
    let summary = summary.to_string();
    assert!(summary.starts_with("CPU fallback spans: 9 (bitz.arithmetic=1"));
    assert!(summary.contains("cuda.whir.auxiliary.open=1"));
    assert!(summary.contains("host preparation mext.witness.committed_rows: 1 spans, 12.000 ms"));
    Ok(())
}

// keep: (b) enabled device work and memory fallbacks fail even with no CPU spans
#[test]
fn reports_fallback_counters_without_spans() -> Result<(), Failure> {
    let mut case = workload_cases(18).next().ok_or("missing real T18 case")?;
    case.configuration = case.configuration.with(Addon::Xbigint);
    let cpu = timed_run(Vec::new());
    let mut device = device_run(Vec::new());
    device.work.commits = 0;
    device.router_cycles = 0;
    device.memory_fallbacks.read = 2;
    let mut summary = FallbackSummary::default();
    let mut failures = Vec::new();
    let evidence = summary.record(&case, &cpu, &device, "real T18", &mut failures);
    assert_eq!(evidence["span_count"], 0);
    assert_eq!(evidence["memory_fallback_call_count"], 2);
    assert_eq!(evidence["memory"], json!([{"stage": "read", "count": 2}]));
    assert_eq!(
        evidence["zero_device_work"],
        json!(["commits", "router_cycles"])
    );
    assert_eq!(
        failures,
        [
            "real T18: memory.read recorded 2 CPU fallback calls",
            "real T18: enabled device_work.commits is zero",
            "real T18: enabled device_work.router_cycles is zero",
        ]
    );
    assert!(summary
        .to_string()
        .contains("CPU fallback spans: 0 | memory fallback calls: 2"));
    Ok(())
}

// keep: (b) a launch alone does not establish that the device finished a batch
#[test]
fn require_completed_reduction_and_bitz_on_ethereum() -> Result<(), Failure> {
    let case = workload_cases(26)
        .find(|case| case.log_t == 26 && matches!(case.real, Some(Workload::Ethereum)))
        .ok_or("missing Ethereum T26 fixture")?;
    let cpu = timed_run(Vec::new());
    let mut device = device_run(vec![
        span(0, None, "rv64i.reduce.cycles", 1),
        span(1, None, "bitz.arithmetic", 1),
    ]);
    device.reduce_cycles = 0;
    device.bitz = 0;
    let mut failures = Vec::new();
    let evidence = FallbackSummary::default().record(&case, &cpu, &device, "T26", &mut failures);
    assert_eq!(
        evidence["zero_device_work"],
        json!(["reduce_cycles", "bitz"])
    );
    assert_eq!(failures.len(), 2);
    Ok(())
}

// keep: (b) the synthetic audit declares device trace expansion as well
#[test]
fn synthetic_cases_report_missing_trace_expansion() {
    let cpu = timed_run(Vec::new());
    let mut device = device_run(Vec::new());
    device.expansions = 0;
    let mut summary = FallbackSummary::default();
    for case in cases(26) {
        let mut failures = Vec::new();
        let label = case.label();
        let evidence = summary.record(&case, &cpu, &device, &label, &mut failures);
        assert_eq!(evidence["zero_device_work"], json!(["expansions"]));
        assert_eq!(
            failures,
            [format!("{label}: enabled device_work.expansions is zero")]
        );
    }
}

// keep: (a) no fixture admits CPU bytecode or reduction work under a CUDA run
#[test]
fn fixture_fallbacks_are_rejected() -> Result<(), Failure> {
    let mut case = cases(16).pop().ok_or("missing T16 case")?;
    let cpu = timed_run(Vec::new());
    let mut device = device_run(vec![
        span(0, None, "cuda.memory.bytecode.cpu", 0),
        span(1, Some(0), "cuda.memory.bytecode.record_check.cpu", 0),
    ]);
    device.memory_fallbacks = MemoryWork {
        bytecode: 1,
        ..Default::default()
    };
    let mut summary = FallbackSummary::default();
    let mut failures = Vec::new();
    let evidence = summary.record(&case, &cpu, &device, "bitz_aux T16", &mut failures);
    assert_eq!(evidence["span_count"], 2);
    assert_eq!(evidence["unexpected_span_count"], 2);
    assert_eq!(
        evidence["memory"],
        json!([{"stage": "bytecode", "count": 1}])
    );
    assert_eq!(failures.len(), 3);
    failures.clear();
    case.log_t = 26;
    let evidence = summary.record(&case, &cpu, &device, "bitz_aux T26", &mut failures);
    assert_eq!(evidence["unexpected_span_count"], 2);
    assert_eq!(evidence["memory"][0]["count"], 1);
    assert_eq!(failures.len(), 3);

    let mask = cases(20)
        .into_iter()
        .find(|case| case.workload == "mixed_eth" && case.log_t == 20)
        .ok_or("missing mask-63 T20 case")?;
    let mut device = device_run(vec![span(0, None, "cuda.reduce_cycles.cpu", 0)]);
    device.router_cycles = 0;
    failures.clear();
    let evidence = summary.record(&mask, &cpu, &device, "mixed_eth T20", &mut failures);
    assert_eq!(evidence["unexpected_span_count"], 1);
    assert_eq!(evidence["zero_device_work_count"], 1);
    assert_eq!(failures.len(), 2, "{failures:?}");
    Ok(())
}

// keep: (b) neither mask nor trace size exempts a GPU proof from RAM execution
#[test]
fn mask63_ram_fallbacks_always_fail() -> Result<(), Failure> {
    let cpu = timed_run(Vec::new());
    let mut device = device_run(vec![
        span(0, None, "cuda.memory.read.cpu", 0),
        span(1, None, "cuda.memory.value.cpu", 0),
    ]);
    device.memory_fallbacks.read = 1;
    device.memory_fallbacks.value = 1;
    let mut summary = FallbackSummary::default();
    for (log_t, real) in [
        (18, None),
        (20, None),
        (22, None),
        (24, None),
        (25, None),
        (26, None),
        (20, Some(Workload::Ethereum)),
    ] {
        let mut case = cases(22)
            .into_iter()
            .find(|case| case.config == "mask63" && case.log_t == log_t.min(22))
            .ok_or("missing mask-63 case")?;
        (case.log_t, case.real) = (log_t, real);
        let mut failures = Vec::new();
        let evidence = summary.record(&case, &cpu, &device, &case.label(), &mut failures);
        assert_eq!(evidence["unexpected_span_count"], 2);
        assert_eq!(
            evidence["spans"],
            json!([
                {"stage": "cuda.memory.read.cpu", "gpu_ms": 0.0, "reason": "cpu_span"},
                {"stage": "cuda.memory.value.cpu", "gpu_ms": 0.0, "reason": "cpu_span"},
            ])
        );
        assert_eq!(evidence["memory_fallback_call_count"], 2);
        assert_eq!(
            evidence["memory"],
            json!([
                {"stage": "read", "count": 1},
                {"stage": "value", "count": 1},
            ])
        );
        assert_eq!(failures.len(), 4, "{failures:?}");
    }
    let summary = summary.to_string();
    assert!(summary.contains("cuda.memory.read.cpu=7, cuda.memory.value.cpu=7"));
    assert!(summary.contains("memory fallback calls: 14"));
    Ok(())
}

// keep: (e) only exact typed refusals may omit a CUDA comparison.
#[test]
fn refusal_cases_require_the_exact_miss_and_zero_work() -> Result<(), Failure> {
    let negative: Vec<_> = cases(26)
        .into_iter()
        .filter(|case| case.configuration.mask() == 63)
        .collect();
    assert!(negative.iter().map(|case| case.log_t).eq([18, 20, 22]));
    for mut case in negative {
        let configuration = case.configuration;
        let miss = CapabilityMiss::Configuration { configuration };
        let target = case.target(false, Err(miss))?;
        assert_eq!(target, Target::Refused(miss));
        assert!(case.target(false, Ok(())).is_err());
        assert!(case
            .target(false, Err(CapabilityMiss::ZicclsmControl { configuration }))
            .is_err());
        case.configuration = Configuration::from_mask(19).ok_or("missing mask 19")?;
        let control = CapabilityMiss::ZicclsmControl {
            configuration: case.configuration,
        };
        assert_eq!(case.target(false, Err(control))?, Target::Refused(control));
        assert!(case.target(false, Err(miss)).is_err());
    }
    let case = cases(16).pop().ok_or("missing BitZ fixture")?;
    let mut run = timed_run(Vec::new());
    let missing = |target, run: &Run| {
        let mut failures = Vec::new();
        let _ = group_records(
            &case,
            false,
            run,
            (target, None),
            0.0,
            &mut failures,
            &mut FallbackSummary::default(),
        );
        failures
    };
    assert_eq!(missing(case.target(false, Ok(()))?, &run).len(), 1);
    assert_eq!(
        missing(case.target(true, Ok(()))?, &run),
        Vec::<String>::new()
    );
    run.telemetry.launches = 1;
    let configuration = Configuration::from_mask(63).ok_or("missing mask 63")?;
    assert_eq!(
        missing(
            Target::Refused(CapabilityMiss::Configuration { configuration }),
            &run
        )
        .len(),
        1
    );
    Ok(())
}

// keep: (e) resident status and witness production require exact producer evidence.
#[test]
fn resident_producers_reject_missing_or_duplicated_work_and_copies() {
    let mut spans = vec![
        span(0, None, "cuda.outer.resident", 1),
        span(1, Some(0), "cuda.outer.resident.upload", 0),
        span(2, Some(0), "cuda.outer.resident.status", 0),
        span(3, None, "bitz.witness.payload", 1),
    ];
    spans[0].telemetry.d2h_bytes = 16;
    spans[2].telemetry.d2h_bytes = 16;
    let valid = |spans: &[SpanRecord], populated| {
        let mut failures = Vec::new();
        check_resident_producers(spans, populated, "fixture", &mut failures);
        failures.is_empty()
    };
    assert!(valid(&spans, true));
    assert!(!valid(&spans, false));
    assert!(valid(&spans[..3], false));
    assert!(!valid(&spans[..3], true));
    for i in 0..spans.len() {
        let mut duplicate = spans.clone();
        duplicate.push(spans[i]);
        assert!(!valid(&duplicate, true));
        for upload in [false, true] {
            let mut copies = spans.clone();
            if upload {
                copies[i].telemetry.h2d_bytes += 1;
            } else {
                copies[i].telemetry.d2h_bytes += 1;
            }
            assert!(!valid(&copies, true));
        }
    }
    spans.push(span(4, None, "cuda.outer.split", 0));
    assert!(!valid(&spans, true));
}

// keep: (d) golden JSONL emitter reconciles overlapping worker, grind, absence, dual guards, VRAM peaks, frozen router gates, and rejects slow or missing passes
#[test]
fn exclusive_receipts_golden_jsonl_and_failure_modes() -> Result<(), Failure> {
    use std::ops::Range;

    use binary_jolt_cuda::device::schedule::receipts::guards::c_validate_guards;
    use binary_jolt_cuda::device::schedule::receipts::{
        Clock, Declaration, Guard, Invalid, Key, Measurement, Receipt, Session, VramSummary, Work,
    };
    use binary_jolt_verifier::{continuation::Role, HashSuite};

    use super::receipts::{
        emit_exclusive_receipts, planned_host_stages, router_proof_receipts, FrozenRouterPlan,
        WORKER_SPAN,
    };
    use crate::timing::RouterTiming;

    let session = Session {
        run: "i1b-golden",
        sha: [0xab; 20],
        device: 0,
        suite: HashSuite::Keccak256,
        workload: "mixed_rv64im/rv64im/T10",
        cut: 1,
        role: Role::Middle,
        route: "joint",
        generation: 7,
        pass: 2,
        warm: true,
        diagnostic: true,
        model_version: 1,
    };
    let (_, val_ms, val_guards) =
        c_validate_guards(65_539, 32 * 65_539, 32 * 65_539, 65_536).ok_or("validate guard")?;
    type Spec<'a> = (&'a str, Clock, Option<u64>, Range<u64>, f64, &'a [Guard]);
    let specs: [Spec<'_>; 7] = [
        ("driver", Clock::DeviceStream(0), None, 0..80_000, 0.05, &[]),
        (
            "interpret",
            Clock::DeviceStream(0),
            Some(0),
            10_000..60_000,
            0.05,
            &[],
        ),
        (
            "grind",
            Clock::DeviceStream(0),
            Some(1),
            20_000..40_000,
            0.05,
            &[],
        ),
        (
            "cuda.c.validate",
            Clock::DeviceStream(0),
            Some(0),
            60_000..75_000,
            val_ms,
            &val_guards,
        ),
        (
            "c.worker",
            Clock::DeviceStream(1),
            None,
            50_000..90_000,
            0.05,
            &[],
        ),
        (
            "host.wait",
            Clock::HostThread(0),
            None,
            70_000..96_000,
            0.05,
            &[],
        ),
        ("memory.image", Clock::DeviceStream(0), None, 0..0, 0.0, &[]),
    ];
    let (mut plan, marks): (Vec<_>, Vec<_>) = specs
        .into_iter()
        .enumerate()
        .map(|(i, (op, clock, parent, ns, predicted_ms, guards))| {
            let key = Key {
                clock,
                invocation: 1,
                node: i as u64,
                part: 0,
                group: "i1b",
                operation: op,
                occurrence: 0,
                oracle: 1,
                completion: i as u64,
            };
            let work = (!ns.is_empty()).then_some(Work {
                capacity: 64,
                count: 64,
                bytes: 512,
            });
            (
                Declaration {
                    key,
                    parent,
                    work,
                    predicted_ms,
                    guards,
                },
                Receipt {
                    session,
                    key,
                    measurement: work.map(|work| Measurement {
                        ns,
                        work,
                        trials: u64::from(op == "grind") * 16,
                        cache_hits: 1,
                        fences: 0,
                        device_peaks: matches!(clock, Clock::DeviceStream(_))
                            .then_some((8 << 20, 10 << 20)),
                    }),
                },
            )
        })
        .unzip();
    let vram = Some(VramSummary {
        baseline_used_bytes: 2 << 20,
        peak_live_arena_bytes: 8 << 20,
        max_used_bytes: 10 << 20,
        max_out_of_arena_bytes: 2 << 20,
        vram_samples: 12,
    });
    // Non-single role requires actual chunk_wall_ns.
    assert_eq!(
        emit_exclusive_receipts(session, 0..100_000, &plan, &marks, None, vram).err(),
        Some(Invalid::Wall)
    );
    let (report, rows) =
        emit_exclusive_receipts(session, 0..100_000, &plan, &marks, Some(100_000), vram)?;
    assert!(report.all_within_limits() && rows.len() == 8);
    assert_eq!(
        (&rows[0]["kind"], &rows[0]["sha"], &rows[0]["suite"]),
        (
            &json!("exclusive_receipt"),
            &json!("ab".repeat(20)),
            &json!("keccak256")
        )
    );
    assert_eq!(
        (
            &rows[0]["exclusive_ns"],
            &rows[0]["deducted_ns"],
            &rows[2]["trials"]
        ),
        (&json!(15_000), &json!(65_000), &json!(16))
    );
    assert_eq!(
        (
            &rows[3]["guards"][0]["name"],
            &rows[3]["guards"][0]["passed"]
        ),
        (&json!("c.validate.historical_32mib"), &json!(true))
    );
    assert_eq!(
        (
            &rows[4]["clock_id"],
            &rows[5]["measured_vram_mib"],
            &rows[6]["absent"]
        ),
        (&json!(1), &json!(null), &json!(true))
    );
    assert_eq!(
        (
            &rows[7]["kind"],
            &rows[7]["chunk_wall_ns"],
            &rows[7]["covered_ns"],
            &rows[7]["concurrent_ns"],
            &rows[7]["unexplained_ns"]
        ),
        (
            &json!("exclusive_summary"),
            &json!(100_000),
            &json!(96_000),
            &json!(50_000),
            &json!(4_000)
        )
    );
    assert_eq!(
        (
            &rows[7]["measured_vram_mib"],
            &rows[7]["out_of_arena_bytes"]
        ),
        (&json!(10.0), &json!(2 << 20))
    );

    plan[2].predicted_ms = 0.005;
    let (slow, slow_rows) =
        emit_exclusive_receipts(session, 0..100_000, &plan, &marks, Some(100_000), None)?;
    assert!(
        !slow.all_within_limits()
            && slow_rows[2]["verdict"] == "fail"
            && slow_rows[7]["failed_completions"] == json!([2])
    );

    // Static router + host/worker plans, calibrated device timestamps, and timing guards.
    let mk_rt = |phase: &str, index, start, end| RouterTiming {
        phase: phase.into(),
        index,
        start_ns: Some(start),
        end_ns: Some(end),
    };
    let mut mem_read = span(1, Some(0), "rv64i.memory.read", 1);
    (mem_read.start_ns, mem_read.end_ns, mem_read.thread_id) = (1_000, 101_000, 1);
    let mut worker = span(2, None, WORKER_SPAN, 1);
    (worker.start_ns, worker.end_ns, worker.thread_id) = (20_000, 80_000, 2);
    let mut root = span(0, None, "audit.prove", 1);
    (root.start_ns, root.end_ns, root.thread_id) = (1_000, 101_000, 1);
    let mut run = timed_run(vec![root, mem_read, worker]);
    (run.root, run.wall_ns) = (Some(0), 1_000..101_000);
    let frozen = FrozenRouterPlan::new(1, true, 10.0, planned_host_stages(&run, true));
    assert_eq!(
        router_proof_receipts(session, &frozen, &run, Some(100_000), vram).err(),
        Some(Invalid::Missing(0))
    );
    run.router_plan = Some(vec![
        ("interpret".into(), 0),
        ("round".into(), 0),
        ("grind".into(), 4),
        ("terminal".into(), 5),
    ]);
    run.router_timings = vec![
        mk_rt("graph", 0, 2_000, 92_000),
        mk_rt("interpret", 0, 7_000, 27_000),
        mk_rt("round", 0, 27_000, 57_000),
        mk_rt("grind", 4, 57_000, 72_000),
        mk_rt("terminal", 5, 72_000, 87_000),
    ];
    let (router_report, router_rows) =
        router_proof_receipts(session, &frozen, &run, Some(100_000), vram)?;
    assert!(
        router_report.all_within_limits()
            && router_report.by_completion[&0].exclusive_ns == 10_000
            && router_report.by_completion[&6].exclusive_ns == 60_000
            && router_rows.len() == 8
    );
    assert_eq!(
        router_rows[0]["guards"][0]["name"],
        "ic4.router_cycles.control"
    );
    assert_eq!(
        (&router_rows[6]["group"], &router_rows[6]["operation"]),
        (&json!("worker"), &json!(WORKER_SPAN))
    );

    // Missing declared certificate worker, missing scheduled grind, and extra terminal fail.
    let mut no_worker = timed_run(run.spans[..2].to_vec());
    (
        no_worker.root,
        no_worker.wall_ns,
        no_worker.router_plan,
        no_worker.router_timings,
    ) = (
        run.root,
        run.wall_ns.clone(),
        run.router_plan.clone(),
        run.router_timings
            .iter()
            .map(|t| {
                mk_rt(
                    &t.phase,
                    t.index,
                    t.start_ns.unwrap_or(0),
                    t.end_ns.unwrap_or(0),
                )
            })
            .collect(),
    );
    assert_eq!(
        router_proof_receipts(session, &frozen, &no_worker, Some(100_000), vram).err(),
        Some(Invalid::Missing(6))
    );
    no_worker.spans.push(worker);
    no_worker.router_timings.retain(|t| t.phase != "grind");
    assert_eq!(
        router_proof_receipts(session, &frozen, &no_worker, Some(100_000), vram).err(),
        Some(Invalid::Missing(3))
    );
    run.router_timings
        .push(mk_rt("terminal", 5, 87_000, 91_000));
    assert_eq!(
        router_proof_receipts(session, &frozen, &run, Some(100_000), vram).err(),
        Some(Invalid::Unknown(5))
    );
    let _ = run.router_timings.pop();

    // A 1-second graph blows past the frozen pre-run budget and fails the gate.
    run.wall_ns = 1_000..1_001_001_000;
    run.spans[1].end_ns = 1_001_001_000;
    run.router_timings[0].end_ns = Some(1_000_002_000);
    let (slow_router, _) =
        router_proof_receipts(session, &frozen, &run, Some(1_001_000_000), vram)?;
    assert!(!slow_router.all_within_limits() && slow_router.failed_completions().contains(&0));
    Ok(())
}
