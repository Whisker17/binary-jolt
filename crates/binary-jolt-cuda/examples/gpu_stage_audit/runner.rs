mod emission;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::{fs, io};

use binary_jolt_cuda::device::schedule::receipts::Session as ReceiptSession;
use binary_jolt_cuda::device::whir::trace_retains_codeword;
use binary_jolt_cuda::device::{vram_summary, ExpandCapacity};
use binary_jolt_cuda::{fits, CudaBackend, DeviceTelemetry, MemoryTelemetry, StageTelemetry};
use binary_jolt_prover::prover::CpuBackend;
use binary_jolt_verifier::continuation::Role;
use serde_json::json;
use tracing::subscriber::NoSubscriber;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::Layer;

use super::continuations::ChunkWork;
use super::fixture::Fixture;
use super::shape::{session_shape, Probe, SessionShape};
use super::stage_report::{
    check_static, group_records, receipts as audit_receipts, DeviceRun, FallbackSummary,
};
use super::timing::{prove_timed, Recorder};
use super::workload::{
    cases, prepare_case, workload_cases, Case, Target, BITZ_AUDIT_ITERS, BITZ_AUDIT_T26_ITERS,
};
use super::{continuations, debug, mib, workloads, Failure, Options};
use emission::LABEL;

fn legacy_fixture(case: &Case) -> Result<(Fixture, usize), Failure> {
    let iters = match (case.device_records, case.log_t) {
        (true, 26) => BITZ_AUDIT_T26_ITERS,
        (true, _) => BITZ_AUDIT_ITERS,
        _ => Case::iterations(case.log_t),
    };
    prepare_case(case, iters)
}

/// Proves `case` on the CPU and the GPU and writes its records to `sink`.
fn audit_case(
    case: &Case,
    options: &Options,
    recorder: &Recorder,
    sink: &mut impl Write,
    failures: &mut Vec<String>,
    fallback_summary: &mut FallbackSummary,
) -> Result<(), Failure> {
    let label = case.label();
    let (fixture, patches, mut geometry) = if let Some(workload) = case.real {
        let (fixture, mut geometry) = workloads::prepare(case, workload)?;
        geometry.fields["stage"] = json!("workload_geometry");
        geometry.fields["workload"] = json!(case.workload);
        geometry.fields["config"] = json!(case.config);
        geometry.fields["log_t"] = json!(case.log_t);
        let planned = if options.geometry_only {
            workloads::plan_geometry(&fixture, &mut geometry)
        } else {
            Ok(())
        };
        if let Err(error) = &planned {
            geometry.fields["arena_refusal"] = json!(error.to_string());
        }
        writeln!(io::stderr().lock(), "{}", geometry.fields)?;
        writeln!(sink, "{}", geometry.fields)?;
        sink.flush()?;
        planned?;
        (fixture, geometry.outer_patches, Some(geometry))
    } else {
        let (fixture, patches) = legacy_fixture(case)?;
        (fixture, patches, None)
    };
    if options.geometry_only {
        return Ok(());
    }
    let probe = Probe::for_case(case, patches);
    let cpu_cold = prove_timed(recorder, &fixture, &probe)?;
    let cpu_warm = prove_timed(recorder, &fixture, &CpuBackend)?;
    if cpu_warm.bytes != cpu_cold.bytes {
        failures.push(format!("{label}: the two CPU proofs differ"));
    }
    if [cpu_cold.telemetry, cpu_warm.telemetry]
        .into_iter()
        .any(|work| work != DeviceTelemetry::default())
    {
        return Err(format!("{label}: CPU baseline submitted device work").into());
    }
    let target = case.target(
        options.cpu_only,
        probe
            .capability
            .take()
            .ok_or("the proof ran no outer batch")?,
    )?;
    if matches!(target, Target::Refused(_)) {
        for (warm, cpu) in [(false, &cpu_cold), (true, &cpu_warm)] {
            for record in group_records(
                case,
                warm,
                cpu,
                (target, None),
                0.0,
                failures,
                fallback_summary,
            ) {
                writeln!(sink, "{record}")?;
            }
        }
        sink.flush()?;
        return Ok(());
    }
    let capacity = geometry.as_ref().map_or_else(
        || {
            ExpandCapacity::for_trace(
                u32::from(case.log_t),
                case.configuration.zicclsm(),
                fixture.witness.bytecode().rows().len(),
            )
        },
        |geometry| geometry.capacity,
    );
    let SessionShape {
        shape,
        family_capacity,
        layout,
        opening_rounds,
        live_records,
    } = session_shape(&probe, case, &fixture, patches, capacity)?;
    if !shape.matches_router_trace(&layout, fixture.preprocessing.bytecode()) {
        return Err("planned routers disagree with the checked trace".into());
    }
    if case.device_records && (live_records == 0 || case.single_record() != (live_records == 1)) {
        return Err(format!("{label}: unexpected M record count {live_records}").into());
    }
    let case = &Case {
        device_records: live_records != 0,
        ..*case
    };
    let plan = fits(&shape).map_err(debug)?;
    if let Some(geometry) = &mut geometry {
        geometry.fields["program_reserve_bytes"] = json!(workloads::check_arena(&plan, capacity)?);
        geometry.fields["arena_bytes"] = json!(plan.bytes());
        geometry.fields["upload_bytes"] = json!(plan.upload_bytes());
        if let Some(family) = family_capacity {
            geometry.fields["reduce_family_capacity"] = json!({
                "jobs": family.job_fields,
                "constants": family.const_fields,
                "work": family.work_fields,
            });
        }
    }
    let backend = if target == Target::Cuda {
        match CudaBackend::new(0, &shape) {
            Ok(backend) => Some(backend),
            Err(error) => {
                failures.push(format!("{label}: no GPU run: {error:?}"));
                None
            }
        }
    } else {
        None
    };
    let planned_mib = mib(backend
        .as_ref()
        .map_or(plan.bytes(), CudaBackend::arena_bytes));
    let session = backend
        .as_ref()
        .map(|backend| backend.session(&shape).map_err(debug))
        .transpose()?;
    if session
        .as_ref()
        .is_some_and(|session| !session.stage_image(&fixture.preprocessing))
    {
        failures.push(format!("{label}: no committed image to stage"));
    }
    for (warm, cpu) in [(false, &cpu_cold), (true, &cpu_warm)] {
        let device = match &session {
            Some(session) => {
                let before = ChunkWork::sample(session);
                let stages = session.stage_telemetry();
                let memory = session.memory_telemetry();
                let expanded = session.expand_telemetry();
                let run = prove_timed(recorder, &fixture, session)?;
                let work = ChunkWork::sample(session).since(before);
                let after = session.stage_telemetry();
                let after_memory = session.memory_telemetry();
                if let Some(key) = fixture.preprocessing.verifier().key() {
                    check_static(&run, key.metadata().geometry, !warm, &label, failures)?;
                }
                run.validate_traffic()?;
                let mut executions = session.executions();
                if executions.len() != usize::from(warm) + 1 {
                    return Err("expected one CUDA execution per run".into());
                }
                let execution = executions.pop().ok_or("missing CUDA execution")?;
                Some(DeviceRun {
                    run,
                    execution,
                    work: work.trace,
                    outer_decline: session.outer_decline(),
                    resident_outer: work.resident_outer,
                    retain_trace_codeword: trace_retains_codeword(&plan)
                        && backend
                            .as_ref()
                            .is_some_and(|backend| backend.arena_bytes() == plan.bytes()),
                    opening_rounds,
                    stages: StageTelemetry {
                        ingress: after.ingress.since(stages.ingress),
                        commit: after.commit.since(stages.commit),
                        open: after.open.since(stages.open),
                        outer: after.outer.since(stages.outer),
                        router_slots: after.router_slots.since(stages.router_slots),
                        router_cycles: after.router_cycles.since(stages.router_cycles),
                    },
                    memory: work.memory,
                    memory_fallbacks: work.memory_fallbacks,
                    memory_stages: MemoryTelemetry {
                        read: after_memory.read.since(memory.read),
                        image: after_memory.image.since(memory.image),
                        value: after_memory.value.since(memory.value),
                        bytecode: after_memory.bytecode.since(memory.bytecode),
                    },
                    router_slots: work.router_slots,
                    router_cycles: work.router_cycles,
                    reduce_cycles: work.reduce_cycles,
                    bitz: work.bitz,
                    expansions: work.expansions,
                    expand_telemetry: session.expand_telemetry().since(expanded),
                })
            }
            None => None,
        };
        if let Some(device) = &device {
            if geometry.is_some() {
                let fallback_pct = if device.expansions == 1 { 0 } else { 100 };
                writeln!(
                    io::stderr().lock(),
                    "{label} warm={warm} expand_fallback_pct={fallback_pct}"
                )?;
                if fallback_pct != 0 {
                    failures.push(format!(
                        "{label} warm={warm}: trace expansion fell back to the CPU"
                    ));
                }
            }
        }
        let diagnostic_check = if warm && options.diagnostic {
            if let (Some(session), Some(normal)) = (&session, &device) {
                let router_plan = audit_receipts::FrozenRouterPlan::new(
                    case.log_t,
                    normal.router_cycles > 0,
                    normal.run.total_ms,
                    audit_receipts::planned_host_stages(&normal.run, false),
                );
                let diag_recorder = recorder.with_diagnostic(true);
                session.set_diagnostic(true);
                let diag_result = prove_timed(&diag_recorder, &fixture, session);
                session.set_diagnostic(false);
                let diag_run = diag_result?;
                diag_run.validate_traffic()?;
                let diag_exec = session
                    .executions()
                    .pop()
                    .ok_or("missing diagnostic CUDA execution")?;
                let bytes_equal = diag_run.bytes == normal.run.bytes;
                let structure_equal = diag_exec.same_proof_structure(&normal.execution);
                if !bytes_equal {
                    failures.push(format!(
                        "{label}: diagnostic proof bytes differ from normal proof"
                    ));
                }
                if !structure_equal {
                    failures.push(format!(
                        "{label}: diagnostic execution structure differs from normal proof"
                    ));
                }
                if !diag_exec.diagnostic
                    || normal.execution.diagnostic
                    || !diag_exec.matches_session(session.session_id(), normal.execution.proof + 1)
                {
                    failures.push(format!(
                        "{label}: diagnostic/normal session telemetry flags mismatch"
                    ));
                }
                let (sha, run_id) = (
                    audit_receipts::resolve_audit_sha()?,
                    audit_receipts::resolve_audit_run_id(),
                );
                let receipt_session = ReceiptSession {
                    run: &run_id,
                    sha,
                    device: 0,
                    suite: fixture.preprocessing.verifier().hash_suite(),
                    workload: &label,
                    cut: 0,
                    role: Role::Single,
                    route: "cuda",
                    generation: diag_exec.proof as u64,
                    pass: diag_exec.proof as u32,
                    warm: true,
                    diagnostic: true,
                    model_version: 1,
                };
                let extra_rows = match audit_receipts::router_proof_receipts(
                    receipt_session,
                    &router_plan,
                    &diag_run,
                    None,
                    vram_summary(),
                ) {
                    Ok((report, rows)) => {
                        if !report.all_within_limits() {
                            failures.push(format!(
                                "{label}: exclusive timing gate failed on completions {:?}",
                                report.failed_completions()
                            ));
                        }
                        rows
                    }
                    Err(err) => {
                        failures.push(format!(
                            "{label}: invalid router exclusive receipts: {err:?}"
                        ));
                        Vec::new()
                    }
                };
                let host_clock = diag_run
                    .spans
                    .iter()
                    .find(|s| Some(s.seq) == diag_run.root)
                    .map(|r| json!({ "thread_id": r.thread_id, "start_ns": r.start_ns, "end_ns": r.end_ns }));
                Some((
                    json!({
                        "proof_bytes_equal": bytes_equal,
                        "structure_equal": structure_equal,
                        "normal_ms": normal.run.total_ms,
                        "diagnostic_ms": diag_run.total_ms,
                        "overhead_ms": diag_run.total_ms - normal.run.total_ms,
                        "host_clock": host_clock,
                    }),
                    extra_rows,
                ))
            } else {
                None
            }
        } else {
            None
        };
        for mut record in group_records(
            case,
            warm,
            cpu,
            (target, device.as_ref()),
            planned_mib,
            failures,
            fallback_summary,
        ) {
            if record["stage"] == "prove_total" {
                if let Some((parity, _)) = &diagnostic_check {
                    record["diagnostic_parity"] = parity.clone();
                }
            }
            if let Some(geometry) = &geometry {
                if record["stage"] == "prove_total" {
                    record["geometry"] = geometry.fields.clone();
                    record["geometry"]["expand_fallback_pct"] = json!(device.as_ref().map(|run| {
                        if run.expansions == 1 {
                            0
                        } else {
                            100
                        }
                    }));
                    record["cpu_proof_bytes_equal"] = json!(cpu_warm.bytes == cpu_cold.bytes);
                }
            }
            writeln!(sink, "{record}")?;
        }
        if let Some((_, extra_rows)) = diagnostic_check {
            for row in extra_rows {
                writeln!(sink, "{row}")?;
            }
        }
        sink.flush()?;
    }
    Ok(())
}

/// Runs every selected case, writing `out/stage-timings.jsonl`, and returns
/// the failed checks.
pub(super) fn audit(
    out: &PathBuf,
    options: &Options,
) -> Result<(Vec<String>, FallbackSummary), Failure> {
    let continuation = continuations::selected(options)?;
    let select_real = options.real_workloads
        || options
            .filter
            .as_deref()
            .is_some_and(|filter| filter.contains("real_") || filter.contains("eth_geometry"));
    if options.geometry_only && !select_real {
        return Err("--geometry-only requires the real workload suite".into());
    }
    let candidates = if select_real {
        workload_cases(options.max_log_t).collect()
    } else {
        cases(options.max_log_t)
    };
    let mut selected = candidates
        .into_iter()
        .filter(|case| {
            (options.filter.as_ref()).is_none_or(|filter| case.label().contains(filter.as_str()))
        })
        .peekable();
    let emission = !select_real && emission::selected(options.max_log_t, options.filter.as_deref());
    if !emission && continuation.is_none() && selected.peek().is_none() {
        return Err("no audit case matches the selected filter and trace limit".into());
    }
    let recorder = Recorder::default();
    tracing::subscriber::set_global_default(
        tracing_subscriber::registry().with(recorder.clone().with_filter(LevelFilter::INFO)),
    )?;
    fs::create_dir_all(out)?;
    let mut sink = BufWriter::new(File::create(out.join("stage-timings.jsonl"))?);
    let mut failures = Vec::new();
    let mut fallback_summary = FallbackSummary::default();
    if let Some(log_t) = continuation {
        if let Err(error) = continuations::audit(
            log_t,
            options.cpu_only,
            options.diagnostic,
            &recorder,
            &mut sink,
            &mut failures,
        ) {
            failures.push(format!("continuations/rv64im/T{log_t}: {error}"));
        }
    }
    for case in selected {
        let label = case.label();
        writeln!(io::stderr().lock(), "preparing {label}")?;
        if let Err(error) = audit_case(
            &case,
            options,
            &recorder,
            &mut sink,
            &mut failures,
            &mut fallback_summary,
        ) {
            failures.push(format!("{label}: {error}"));
        }
    }
    if emission {
        writeln!(io::stderr().lock(), "preparing {LABEL}")?;
        // Keep per-segment recorder allocation out of the paired CPU sample.
        tracing::subscriber::with_default(NoSubscriber::default(), || emission::audit(&mut sink))?;
    }
    sink.flush()?;
    Ok((failures, fallback_summary))
}
