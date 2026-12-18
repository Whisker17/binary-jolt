use std::{collections::BTreeMap, io::Write, iter::successors, time::Instant};

use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_cuda::device::schedule::receipts::Session as ReceiptSession;
use binary_jolt_cuda::device::telemetry::ProofExecution;
use binary_jolt_cuda::device::vram_summary;
use binary_jolt_cuda::device::whir::compact_ingress_tiles;
use binary_jolt_cuda::{
    device_configuration_capability, fits, CudaBackend, CudaSession, DeviceTelemetry, DeviceWork,
    MemoryWork, DEVICE_BYTES,
};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{CertificateWorker, ChunkBuilder, ProvenChunk},
    prover::{CpuBackend, ProvingBackend},
};
use binary_jolt_verifier::{
    advice::{AdvicePolicy, AdviceRegion},
    continuation::{Continuation, Role},
    join::{compose, ExecutionStatement, FlatDecoded, NoObserver},
    proof::inspect_checked,
    whir::{fold::FoldForm, params::ParameterSet},
    HashSuite,
};
use jolt_program::execution::TraceInputs;
use rayon::ThreadPoolBuilder;
use serde_json::{json, Value};
mod fixture;
use fixture::{Fixture, PlannedCut, SNAPSHOT_SLOTS};

use super::stage_report::{
    check_resident_producers, check_static, execution_json, peak_rss_mib,
    receipts as audit_receipts, stage_records, whir_traffic, MAX_GAP_PCT, ROUTER_CYCLES,
    ROUTER_SLOTS,
};
use super::timing::{ms, stats, trace_uses_committed_join, Recorder, Run, Stat};
use super::{debug, mib, Failure, Options};

pub(super) const LOG_T: u8 = 26;
const MIN_LOG_T: u8 = 10;
const CHUNKS: u32 = 2;
// At T26, cuda.outer.run submits about 100 launches for spartan.outer with
// hosted sparse BitZ. Count them here alongside WHIR, memory and router launches,
// excluding bitz.arithmetic and tiled cuda.ingress (each checked separately).
const LAUNCH_BOUND: u64 = 200;
// Covers growth-sheet zeroing, tail fills, family overlays, and scratch fill.
const INGRESS_EXTRA_LAUNCHES: u64 = 8;
// BitZ setup launches outside the captured graph count toward this bound.
const BITZ_LAUNCH_BOUND: u64 = 180;
const D2H_BOUND: u64 = 64 << 20;
const WORKLOAD: &str = "continuations";

pub(super) fn selected(options: &Options) -> Result<Option<u8>, Failure> {
    let Some(filter) = options
        .filter
        .as_deref()
        .filter(|filter| filter.starts_with(WORKLOAD))
    else {
        return Ok(None);
    };
    let log_t = options.max_log_t.min(LOG_T);
    let label = format!("{WORKLOAD}/rv64im/T{log_t}");
    if log_t < MIN_LOG_T || !label.contains(filter) {
        return Err(format!(
            "no continuation case matches {filter:?} at --max-log-t {}",
            options.max_log_t
        )
        .into());
    }
    Ok(Some(log_t))
}

impl Fixture {
    fn prove(
        &self,
        recorder: &Recorder,
        proving: &impl ProvingBackend,
        sample_work: impl Fn() -> ChunkWork,
    ) -> Result<StreamRun, Failure> {
        recorder.scoped(|recorder| self.prove_stream(recorder, proving, sample_work))
    }

    fn prove_stream(
        &self,
        recorder: &Recorder,
        proving: &impl ProvingBackend,
        sample_work: impl Fn() -> ChunkWork,
    ) -> Result<StreamRun, Failure> {
        let parameters = ParameterSet::default();
        let backend = BinaryJoltBackend::optimized();
        let advice = vec![0x37; usize::try_from(self.memory.max_untrusted_advice_size)?];
        let (builder, genesis) = recorder.timed(|| {
            let builder = ChunkBuilder::new(
                &self.preprocessing,
                &self.statement,
                self.log_t,
                None,
                &parameters,
            )?;
            if self.advice.is_some() {
                builder.with_untrusted_advice_with_backend(&advice, CHUNKS, proving)
            } else {
                Ok(builder)
            }
        });
        let mut genesis = Some(genesis);
        let (builder, mut sealer) = builder?
            .into_prover_with_backend(&backend, proving)?
            .into_parts();
        let worker = CertificateWorker::new()?;
        let mut outputs = Vec::<ProvenChunk>::new();
        let mut timings = Vec::new();
        let mut work = Vec::new();
        let execution = builder.plan_execution(
            |domains, image| {
                Ok(self.tracer.start_scout_with_ram(
                    &self.source,
                    TraceInputs::new(Vec::new(), advice, Vec::new(), self.memory),
                    domains,
                    Some(image),
                )?)
            },
            |scout| {
                let actual = scout.device();
                let expected = &self.statement.device;
                if actual.panic != expected.panic
                    || actual.memory_layout != expected.memory_layout
                    || actual.inputs != expected.inputs
                    || actual.outputs != expected.outputs
                    || actual.trusted_advice != expected.trusted_advice
                {
                    return Err("scout public I/O differs from the statement".into());
                }
                Ok(())
            },
            |assembler, plan| -> Result<bool, Failure> {
                let scout_spans = recorder.take();
                let before = sample_work();
                let (proved, mut run) = recorder.timed(|| {
                    let chunk = assembler.assemble_planned(plan, || {})?;
                    // Drain the certificate worker before reconciling the cut's exclusive counters.
                    sealer.prove_assembled(chunk, Some(&worker))?.finish()
                });
                if let Some(genesis) = genesis.take() {
                    include_genesis(&mut run, genesis);
                }
                run.spans.extend(scout_spans);
                outputs.push(proved?);
                timings.push(run);
                work.push(sample_work().since(before));
                Ok(true)
            },
        )?;
        if execution.is_none() || outputs.len() != CHUNKS as usize {
            return Err(format!("expected {CHUNKS} complete chunks, got {}", outputs.len()).into());
        }
        let context = sealer.advised_execution();
        if context.is_some() != self.advice.is_some() {
            return Err("continuation advice context differs from the fixture".into());
        }
        let (chunks, certificates): (Vec<_>, Vec<_>) = outputs
            .into_iter()
            .map(|output| (output.chunk, output.certificate))
            .unzip();
        let snapshot = chunks
            .first()
            .and_then(|first| first.statement.continuation.as_ref())
            .and_then(Continuation::snapshot_out)
            .ok_or("missing outgoing snapshot")?;
        if snapshot.n() != self.snapshot_log_words {
            return Err(format!(
                "snapshot spans 2^{} words, expected 2^{}",
                snapshot.n(),
                self.snapshot_log_words
            )
            .into());
        }
        let certificates = certificates.into_iter().flatten().collect::<Vec<_>>();
        if certificates.len() + 1 != chunks.len() {
            return Err("missing snapshot certificate".into());
        }
        let verifier = self.preprocessing.verifier();
        let statement = ExecutionStatement {
            statement: self.statement.clone(),
            n_max: CHUNKS,
        };
        let mut request = FlatDecoded::new(verifier, &statement, &chunks, &certificates);
        if context.is_some() {
            request.policy = AdvicePolicy::Require;
        }
        let start = Instant::now();
        tracing::info_span!("continuation.block.join").in_scope(|| compose(request, NoObserver))?;
        let join_ms = ms(start.elapsed());
        let plans = chunks
            .iter()
            .zip(&mut timings)
            .map(|(chunk, timing)| {
                let checked = inspect_checked(&chunk.proof, verifier, &chunk.statement)?;
                timing.committed_join = trace_uses_committed_join(
                    checked.families().placement().log_rows(),
                    checked.static_geometry(),
                )?;
                timing.bytes.clone_from(&chunk.proof);
                self.placed_cut(checked.families().clone())
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        let certificates = certificates
            .into_iter()
            .zip(&chunks[1..])
            .map(|(certificate, chunk)| {
                let incoming = chunk
                    .statement
                    .continuation
                    .as_ref()
                    .and_then(Continuation::snapshot_in)
                    .ok_or("missing incoming snapshot")?;
                Ok(certificate.to_bytes(incoming.n())?)
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        Ok(StreamRun {
            session_id: 0,
            chunks: timings,
            executions: Vec::new(),
            certificates,
            join_ms,
            plans,
            work,
        })
    }
}

struct StreamRun {
    session_id: u64,
    executions: Vec<ProofExecution>,
    chunks: Vec<Run>,
    certificates: Vec<Vec<u8>>,
    join_ms: f64,
    plans: Vec<PlannedCut>,
    work: Vec<ChunkWork>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ChunkWork {
    pub(super) trace: DeviceWork,
    pub(super) memory: MemoryWork,
    pub(super) memory_fallbacks: MemoryWork,
    pub(super) expansions: usize,
    pub(super) resident_outer: usize,
    pub(super) router_slots: usize,
    pub(super) router_cycles: usize,
    pub(super) reduce_cycles: usize,
    pub(super) bitz: usize,
}

impl ChunkWork {
    pub(super) fn sample(session: &CudaSession<'_>) -> Self {
        Self {
            trace: session.device_work(),
            memory: session.memory_work(),
            memory_fallbacks: session.memory_fallbacks(),
            expansions: session.expansions(),
            resident_outer: session.resident_outer_runs(),
            router_slots: session.router_slots_work(),
            router_cycles: session.router_cycles_work(),
            reduce_cycles: session.reduce_cycles_work(),
            bitz: session.bitz_runs(),
        }
    }

    pub(super) fn since(self, before: Self) -> Self {
        let memory_since = |now: MemoryWork, before: MemoryWork| MemoryWork {
            read: now.read - before.read,
            image: now.image - before.image,
            value: now.value - before.value,
            bytecode: now.bytecode - before.bytecode,
        };
        Self {
            trace: DeviceWork {
                ingress: self.trace.ingress - before.trace.ingress,
                commits: self.trace.commits - before.trace.commits,
                openings: self.trace.openings - before.trace.openings,
                outer: self.trace.outer - before.trace.outer,
            },
            memory: memory_since(self.memory, before.memory),
            memory_fallbacks: memory_since(self.memory_fallbacks, before.memory_fallbacks),
            expansions: self.expansions - before.expansions,
            resident_outer: self.resident_outer - before.resident_outer,
            router_slots: self.router_slots - before.router_slots,
            router_cycles: self.router_cycles - before.router_cycles,
            reduce_cycles: self.reduce_cycles - before.reduce_cycles,
            bitz: self.bitz - before.bitz,
        }
    }
}

fn include_genesis(run: &mut Run, genesis: Run) {
    run.total_ms += genesis.total_ms;
    run.telemetry = run.telemetry.plus(genesis.telemetry);
    run.router_timings.extend(genesis.router_timings);
    run.spans.extend(genesis.spans.into_iter().map(|mut span| {
        if Some(span.seq) == genesis.root {
            span.name = "continuation.genesis";
            span.parent = run.root;
        }
        span
    }));
}

pub(super) fn budget(log_t: u8, out: &mut impl Write) -> Result<(), Failure> {
    let fixture = Fixture::new(log_t, false)?;
    let cuts = fixture.budget_cuts(log_t)?;
    let shape = fixture.shape(log_t, &cuts)?;
    let plan = fits(&shape).map_err(debug)?;
    if plan.bytes() >= DEVICE_BYTES {
        return Err(format!(
            "continuations: arena {} B exceeds {} B",
            plan.bytes(),
            DEVICE_BYTES
        )
        .into());
    }
    let record = json!({
        "workload": WORKLOAD,
        "config": "rv64im",
        "log_t": log_t,
        "chunks": CHUNKS,
        "committed_sheets": cuts.iter()
            .map(|cut| cut.families.placement().committed_sheets())
            .max(),
        "m_record_domain_exponents": cuts.iter().map(|cut| cut.families
            .integer_placement()
            .and_then(RecordPlacement::log_records))
            .collect::<Vec<_>>(),
        "bitz_aux_row_exponents": cuts.iter().map(|cut| cut.integer.auxiliary()
            .map(|source| source.geometry().log_rows))
            .collect::<Vec<_>>(),
        "snapshot_log_words": fixture.snapshot_log_words,
        "snapshot_slots": SNAPSHOT_SLOTS,
        "advice_bytes": fixture.memory.max_untrusted_advice_size,
        "arena_bytes": plan.bytes(),
        "device_bytes": DEVICE_BYTES,
        "fits": true,
    });
    writeln!(out, "{record}")?;
    Ok(())
}

pub(super) fn audit(
    log_t: u8,
    cpu_only: bool,
    diagnostic: bool,
    recorder: &Recorder,
    sink: &mut impl Write,
    failures: &mut Vec<String>,
) -> Result<(), Failure> {
    // T26 replay and WHIR work need more stack than the default Rayon worker.
    ThreadPoolBuilder::new()
        .stack_size(16 << 20)
        .build_global()?;
    let fixture = Fixture::new(log_t, false)?;
    let cpu = fixture.prove(recorder, &CpuBackend, ChunkWork::default)?;
    let shape = fixture.shape(log_t, &cpu.plans)?;
    let plan = fits(&shape).map_err(debug)?;
    let label = format!("{WORKLOAD}/rv64im/T{log_t}");
    if plan.bytes() >= DEVICE_BYTES {
        return Err(format!(
            "{label}: arena {} B exceeds {} B",
            plan.bytes(),
            DEVICE_BYTES
        )
        .into());
    }
    let prove_gpu = || -> Result<_, Failure> {
        device_configuration_capability(fixture.preprocessing.bytecode().configuration())
            .map_err(debug)?;
        let backend = CudaBackend::new(0, &shape).map_err(debug)?;
        let session = backend.session(&shape).map_err(debug)?;
        if !session.stage_image(&fixture.preprocessing) {
            return Err("no committed image to stage".into());
        }
        let gpu_recorder = recorder.with_diagnostic(diagnostic);
        session.set_diagnostic(diagnostic);
        let run = fixture.prove(&gpu_recorder, &session, || ChunkWork::sample(&session));
        session.set_diagnostic(false);
        let mut run = run?;
        run.session_id = session.session_id();
        run.executions = session.executions();
        if run.executions.len() != run.chunks.len() {
            return Err("missing or duplicate cut execution".into());
        }
        Ok(run)
    };
    let gpu = match (!cpu_only).then(prove_gpu).transpose() {
        Ok(gpu) => gpu,
        Err(error) => {
            failures.push(format!("{label}: no GPU run: {error}"));
            None
        }
    };
    let base = json!({
        "workload": WORKLOAD,
        "config": "rv64im",
        "log_t": log_t,
        "warm": false,
        "planned_vram_mib": mib(plan.bytes()),
        "measured_vram_mib": null,
        "peak_rss_mib": peak_rss_mib(),
    });
    let mut join = base.clone();
    join["stage"] = json!("continuation.block.join");
    join["kind"] = json!("host");
    join["top_level"] = json!(false);
    join["cpu_ms"] = json!(cpu.join_ms);
    join["gpu_ms"] = json!(gpu.as_ref().map(|run| run.join_ms));
    writeln!(sink, "{join}")?;
    let advice_encodes = fixture
        .advice
        .map(AdviceRegion::schedule)
        .transpose()?
        .map(|schedule| {
            let levels = schedule.levels();
            if levels
                .iter()
                .all(|level| level.k > 0 && level.kind.fold_form() == FoldForm::Affine)
            {
                levels.len().saturating_sub(1)
            } else {
                0
            }
        });
    let diagnostic_ctx = match (diagnostic, &gpu) {
        (true, Some(device)) => Some(DiagnosticContext::resolve(
            fixture.preprocessing.verifier().hash_suite(),
            &label,
            log_t,
            device.session_id,
        )?),
        _ => None,
    };
    for (index, cpu_chunk) in cpu.chunks.iter().enumerate() {
        let gpu_chunk = gpu.as_ref().map(|run| &run.chunks[index]);
        let mut chunk = base.clone();
        chunk["chunk_index"] = json!(index);
        // Give each chunk a distinct workload key in report consumers that
        // group on workload/config/log_t/warm.
        chunk["workload"] = json!(format!("{WORKLOAD}/chunk-{index}"));
        let (cpu_stats, cpu_gap) = stats(cpu_chunk);
        let (gpu_stats, gpu_gap) = gpu_chunk.map_or_else(
            || (BTreeMap::new(), None),
            |run| {
                let (stats, gap) = stats(run);
                (stats, Some(gap))
            },
        );
        let work = gpu
            .as_ref()
            .map_or_else(ChunkWork::default, |run| run.work[index]);
        for record in stage_records(
            &chunk,
            &cpu_stats,
            &gpu_stats,
            work.memory,
            work.bitz > 0,
            |stage| match stage {
                "rv64i.spartan.outer" => Some(work.trace.outer),
                ROUTER_SLOTS => Some(work.router_slots),
                ROUTER_CYCLES => Some(work.router_cycles),
                _ => None,
            },
        ) {
            writeln!(sink, "{record}")?;
        }
        chunk["stage"] = json!("prove_total");
        chunk["kind"] = json!("total");
        chunk["top_level"] = json!(false);
        chunk["cpu_ms"] = json!(cpu_chunk.total_ms);
        chunk["cpu_unaccounted_gap_pct"] = json!(cpu_gap);
        if let (Some(device), Some(gpu_chunk)) = (&gpu, gpu_chunk) {
            let label = format!("{label} chunk {index}");
            gpu_chunk.validate_traffic()?;
            let proof = &device.executions[index];
            if proof.cut != Some(u32::try_from(index)?)
                || proof.scope.is_none()
                || proof.image != (index == 0)
                || proof.integer != cpu.plans[index].families.has_integer_records()
                || !proof.complete()
                || device.executions[..index]
                    .iter()
                    .any(|prior| prior.scope == proof.scope)
            {
                failures.push(format!("{label}: incorrect proof or producer completions"));
            }
            chunk["execution"] = execution_json(proof);
            let ingress_bound = ingress_launch_bound(
                log_t,
                device.plans[index].families.placement().log_rows(),
                plan.upload_bytes(),
            );
            check_chunk(
                &label,
                index,
                (gpu_chunk, work, &device.plans[index], ingress_bound),
                &gpu_stats,
                gpu_gap.unwrap_or(100.0),
                advice_encodes,
                failures,
            );
            let proof_matches = gpu_chunk.bytes == cpu_chunk.bytes;
            if !proof_matches {
                failures.push(format!("{label}: GPU proof bytes differ from CPU"));
            }
            let certificate_matches =
                (index != 0).then(|| device.certificates[index - 1] == cpu.certificates[index - 1]);
            if certificate_matches == Some(false) {
                failures.push(format!("{label}: GPU certificate bytes differ from CPU"));
            }
            check_static(
                gpu_chunk,
                fixture
                    .preprocessing
                    .verifier()
                    .program()
                    .metadata()
                    .geometry,
                index == 0,
                &label,
                failures,
            )?;
            chunk["whir"] = whir_traffic(gpu_chunk.telemetry);
            chunk["gpu_ms"] = json!(gpu_chunk.total_ms);
            chunk["unaccounted_gap_pct"] = json!(gpu_gap);
            chunk["launches"] = json!(gpu_chunk.telemetry.launches);
            chunk["graph_nodes"] = json!(gpu_chunk.telemetry.graph_nodes);
            chunk["d2h_mib"] = json!(mib(gpu_chunk.telemetry.d2h_bytes));
            chunk["h2d_mib"] = json!(mib(gpu_chunk.telemetry.h2d_bytes));
            chunk["proof_bytes_equal"] = json!(proof_matches);
            chunk["certificate_bytes_equal"] = json!(certificate_matches);
            chunk["device_work"] = device_work(work);
            chunk["memory_work"] = memory_work(work.memory);
            chunk["memory_fallbacks"] = memory_work(work.memory_fallbacks);
        }
        writeln!(sink, "{chunk}")?;
        if let (Some(ctx), Some(device), Some(gpu_chunk)) = (&diagnostic_ctx, &gpu, gpu_chunk) {
            let (rows, cut_failures) = ctx.cut_receipts(
                index,
                &device.executions[index],
                cpu_chunk,
                gpu_chunk,
                work.router_cycles > 0,
            )?;
            failures.extend(cut_failures);
            for row in rows {
                writeln!(sink, "{row}")?;
            }
        }
    }
    sink.flush()?;
    Ok(())
}

struct DiagnosticContext<'a> {
    sha: [u8; 20],
    run_id: String,
    suite: HashSuite,
    label: &'a str,
    log_t: u8,
    session_id: u64,
}

impl<'a> DiagnosticContext<'a> {
    fn resolve(
        suite: HashSuite,
        label: &'a str,
        log_t: u8,
        session_id: u64,
    ) -> Result<Self, Failure> {
        Ok(Self {
            sha: audit_receipts::resolve_audit_sha()?,
            run_id: audit_receipts::resolve_audit_run_id(),
            suite,
            label,
            log_t,
            session_id,
        })
    }

    fn cut_receipts(
        &self,
        index: usize,
        proof: &ProofExecution,
        cpu_chunk: &Run,
        gpu_chunk: &Run,
        expect_router_cycles: bool,
    ) -> Result<(Vec<Value>, Vec<String>), Failure> {
        let mut failures = Vec::new();
        let cut = u32::try_from(index)?;
        let role = match (index, CHUNKS as usize) {
            (0, 1) => Role::Single,
            (0, _) => Role::First,
            (i, n) if i + 1 == n => Role::Last,
            _ => Role::Middle,
        };
        if !proof.diagnostic || !proof.matches_session(self.session_id, index) {
            failures.push(format!(
                "{} chunk {index}: diagnostic telemetry mismatch",
                self.label
            ));
        }
        let chunk_wall_ns = gpu_chunk
            .wall_ns
            .end
            .saturating_sub(gpu_chunk.wall_ns.start);
        let receipt_session = ReceiptSession {
            run: &self.run_id,
            sha: self.sha,
            device: 0,
            suite: self.suite,
            workload: self.label,
            cut,
            role,
            route: "cuda",
            generation: proof.proof as u64,
            pass: cut,
            warm: false,
            diagnostic: true,
            model_version: 1,
        };
        let router_plan = audit_receipts::FrozenRouterPlan::new(
            self.log_t,
            expect_router_cycles,
            cpu_chunk.total_ms,
            audit_receipts::planned_host_stages(cpu_chunk, index > 0),
        );
        let rows = match audit_receipts::router_proof_receipts(
            receipt_session,
            &router_plan,
            gpu_chunk,
            Some(chunk_wall_ns),
            vram_summary(),
        ) {
            Ok((report, rows)) => {
                if !report.all_within_limits() {
                    failures.push(format!(
                        "{} chunk {index}: exclusive timing gate failed on completions {:?}",
                        self.label,
                        report.failed_completions()
                    ));
                }
                rows
            }
            Err(err) => {
                failures.push(format!(
                    "{} chunk {index}: invalid continuation exclusive receipts: {err:?}",
                    self.label
                ));
                Vec::new()
            }
        };
        Ok((rows, failures))
    }
}

fn device_work(work: ChunkWork) -> Value {
    json!({
        "ingress": work.trace.ingress,
        "commits": work.trace.commits,
        "openings": work.trace.openings,
        "outer": work.trace.outer,
        "expansions": work.expansions,
        "resident_outer": work.resident_outer,
        "router_slots": work.router_slots,
        "router_cycles": work.router_cycles,
        "reduce_cycles": work.reduce_cycles,
        "bitz": work.bitz,
    })
}

fn memory_work(work: MemoryWork) -> Value {
    json!({
        "read": work.read,
        "image": work.image,
        "value": work.value,
        "bytecode": work.bytecode,
    })
}

fn ingress_launch_bound(log_t: u8, log_rows: usize, upload_bytes: usize) -> u64 {
    let cycles = 1_usize << log_t;
    let sheets = 1_usize << log_rows.saturating_sub(usize::from(log_t));
    compact_ingress_tiles(cycles, upload_bytes)
        .map_or(0, |tiles| (sheets * tiles) as u64 + INGRESS_EXTRA_LAUNCHES)
}

fn check_submission_counts(
    label: &str,
    (launches, bitz_launches, ingress_launches): (u64, u64, u64),
    ingress_bound: u64,
    failures: &mut Vec<String>,
) {
    if launches == 0 {
        failures.push(format!("{label}: no CUDA launches"));
    }
    if bitz_launches >= BITZ_LAUNCH_BOUND {
        failures.push(format!(
            "{label}: recorded {bitz_launches} BitZ submissions, expected fewer than {BITZ_LAUNCH_BOUND}"
        ));
    }
    if ingress_launches > ingress_bound {
        failures.push(format!(
            "{label}: recorded {ingress_launches} ingress submissions, expected at most {ingress_bound}"
        ));
    }
    match bitz_launches
        .checked_add(ingress_launches)
        .and_then(|excluded| launches.checked_sub(excluded))
    {
        Some(other_launches) if other_launches >= LAUNCH_BOUND => failures.push(format!(
            "{label}: recorded {other_launches} non-BitZ non-ingress submissions, expected fewer than {LAUNCH_BOUND}"
        )),
        None => failures.push(format!(
            "{label}: recorded {bitz_launches} BitZ and {ingress_launches} ingress submissions out of {launches} total submissions"
        )),
        Some(_) => {}
    }
}

fn check_chunk(
    label: &str,
    index: usize,
    (run, work, plan, ingress_bound): (&Run, ChunkWork, &PlannedCut, u64),
    stats: &BTreeMap<(&'static str, bool), Stat>,
    gap: f64,
    advice_encodes: Option<usize>,
    failures: &mut Vec<String>,
) {
    let trace = DeviceWork {
        ingress: 1,
        commits: 1,
        openings: 1,
        outer: 1,
    };
    let memory = MemoryWork {
        read: 1,
        image: usize::from(index == 0),
        value: 1,
        bytecode: 1,
    };
    let populated = plan.families.has_integer_records();
    if work.trace != trace
        || work.memory != memory
        || work.memory_fallbacks != MemoryWork::default()
        || [
            work.expansions,
            work.resident_outer,
            work.router_slots,
            work.router_cycles,
            work.reduce_cycles,
            work.bitz,
        ] != [1, 1, 1, 1, 1, usize::from(populated)]
    {
        failures.push(format!(
            "{label}: expected CUDA execution of all chunk stages: {work:?}"
        ));
    }
    check_resident_producers(&run.spans, populated, label, failures);
    let metadata = run
        .spans
        .iter()
        .filter(|span| span.name == "bitz.witness.metadata")
        .collect::<Vec<_>>();
    if metadata.len() != usize::from(populated)
        || metadata
            .iter()
            .any(|span| span.telemetry.h2d_bytes == 0 || span.telemetry.d2h_bytes != 0)
    {
        failures.push(format!("{label}: wrong BitZ metadata traffic"));
    }
    for span in &run.spans {
        if span.name == "cuda.whir.open.host_fold" {
            failures.push(format!("{label}: strict continuation used {}", span.name));
        }
        if span.name.split('.').any(|part| part == "cpu")
            || (!populated
                && span.name.starts_with("bitz.")
                && span.telemetry != DeviceTelemetry::default())
        {
            failures.push(format!("{label}: unexpected execution of {}", span.name));
        }
    }
    let span_launches = |name: &str| {
        run.spans
            .iter()
            .filter(|span| span.name == name)
            .map(|span| span.telemetry.launches)
            .sum::<u64>()
    };
    check_submission_counts(
        label,
        (
            run.telemetry.launches,
            span_launches("bitz.arithmetic"),
            span_launches("cuda.ingress"),
        ),
        ingress_bound,
        failures,
    );
    if run.telemetry.d2h_bytes >= D2H_BOUND {
        failures.push(format!(
            "{label}: D2H {:.2} MiB reaches the 64 MiB cap",
            mib(run.telemetry.d2h_bytes)
        ));
    }
    if gap >= MAX_GAP_PCT {
        failures.push(format!(
            "{label}: top-level spans miss {gap:.1}% of the proof"
        ));
    }
    let spans: BTreeMap<_, _> = run.spans.iter().map(|span| (span.seq, span)).collect();
    let launched_in = |stage: &str, operation: &str| {
        run.spans
            .iter()
            .filter(|span| {
                span.name == operation
                    && span.telemetry.launches != 0
                    && successors(span.parent, |seq| spans.get(seq)?.parent)
                        .any(|seq| spans.get(&seq).is_some_and(|parent| parent.name == stage))
            })
            .count()
    };
    if let Some(advice_encodes) = advice_encodes.filter(|&levels| index == 0 && levels > 0) {
        let actual = launched_in("rv64i.advice.opening", "cuda.whir.open.regen_ntt");
        if actual != advice_encodes {
            failures.push(format!(
                "{label}: resident advice encoded {actual} later levels, expected {advice_encodes}"
            ));
        }
    }
    let advice: &[(&str, bool)] = if index == 0 && advice_encodes.is_some() {
        &[
            ("rv64i.advice.commit", true),
            ("rv64i.advice.reduction", true),
            ("rv64i.advice.opening", true),
        ]
    } else {
        &[]
    };
    let roles: &[(&str, bool)] = if index == 0 {
        &[
            ("continuation.snapshot.total", true),
            ("continuation.snapshot.sparse_image", false),
            ("continuation.snapshot_columns.final", true),
        ]
    } else {
        &[
            ("continuation.snapshot_columns.initial", true),
            ("continuation.certificate.submit", false),
            ("continuation.certificate.wait", false),
            ("continuation.certificate.open", true),
        ]
    };
    let auxiliary: &[(&str, bool)] = if plan.integer.auxiliary().is_some() {
        &[
            ("bitz.auxiliary_commit", true),
            ("rv64i.integer.open", true),
        ]
    } else {
        &[]
    };
    for &(stage, device) in [
        ("continuation.chunk", false),
        ("continuation.witness", false),
        ("continuation.seal", false),
    ]
    .iter()
    .chain(populated.then_some(&("bitz.arithmetic", true)))
    .chain(auxiliary)
    .chain(advice)
    .chain(roles)
    {
        if matches!(
            stage,
            "continuation.certificate.open" | "rv64i.advice.opening"
        ) && launched_in(stage, "cuda.whir.open.fold") == 0
        {
            failures.push(format!("{label}: no device level-zero fold in {stage}"));
        }
        let recorded = stats
            .iter()
            .any(|(&(name, _), stat)| name == stage && (!device || stat.telemetry.launches != 0));
        if !recorded {
            let qualifier = if device { "active device" } else { "timed" };
            failures.push(format!("{label}: missing {qualifier} span {stage}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use binary_jolt_cuda::{CapabilityMiss, ContinuationPlanError};
    use binary_jolt_prover::{
        commitment::BitsCommitmentProver, error::BinaryJoltProverError,
        prover::backend::AuxiliaryCommitted,
    };
    use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
    use binary_jolt_verifier::bitz::auxiliary::AuxSource;
    use binary_jolt_verifier::transcript::PreparedTranscript;
    use tracing_subscriber::layer::SubscriberExt;

    use super::*;

    // keep: (b) genesis and its child overlap, leaving ten of 100 ms unaccounted.
    #[test]
    fn genesis_children_do_not_hide_the_gap() {
        Recorder::default().scoped(|recorder| {
            let ((), mut genesis) =
                recorder.timed(|| tracing::info_span!("rv64i.advice.commit").in_scope(|| ()));
            let ((), mut chunk) =
                recorder.timed(|| tracing::info_span!("continuation.chunk").in_scope(|| ()));
            genesis.total_ms = 20.0;
            chunk.total_ms = 80.0;
            for span in &mut genesis.spans {
                span.ms = if Some(span.seq) == genesis.root {
                    20.0
                } else {
                    15.0
                };
            }
            for span in &mut chunk.spans {
                span.ms = 70.0;
            }
            include_genesis(&mut chunk, genesis);
            let (stages, gap) = stats(&chunk);
            assert!(stages.contains_key(&("rv64i.advice.commit", false)));
            assert_eq!(gap, 10.0);
        });
    }

    /// The CPU backend, recording each chunk's BitZ auxiliary root.
    #[derive(Default)]
    struct RootProbe(Mutex<Vec<AuxSource>>);

    impl ProvingBackend for RootProbe {
        type Oracle<S: BitsCommitmentProver> = S::DispatchState;
        type Resident = ();

        fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
            state
        }

        fn host_state<S: BitsCommitmentProver>(
            state: S::DispatchState,
        ) -> Result<S::DispatchState, S::DispatchState> {
            Ok(state)
        }

        fn commit_bitz_auxiliary<T: PreparedTranscript>(
            &self,
            source: &AuxSource,
            rows: Arc<[[u64; 4]]>,
            transcript: &mut T,
        ) -> Result<AuxiliaryCommitted, BinaryJoltProverError> {
            if let Ok(mut roots) = self.0.lock() {
                roots.push(source.clone());
            }
            CpuBackend.commit_bitz_auxiliary(source, rows, transcript)
        }
    }

    /// Checks that the counts-only budget predicts each occupied auxiliary root.
    fn prove_declared_root(
        log_t: u8,
        chunks: usize,
        recorder: &Recorder,
        advised: bool,
    ) -> Result<StreamRun, Failure> {
        let fixture = Fixture::new(log_t, advised)?;
        let probe = RootProbe::default();
        let run = fixture.prove(recorder, &probe, ChunkWork::default)?;
        let declared = fixture.budget_cuts(log_t)?;
        let roots = probe.0.into_inner().map_err(|_| "poisoned root probe")?;
        assert_eq!(roots.len(), chunks);
        let root = |source: &AuxSource| (source.geometry(), source.parameters());
        assert_eq!(
            roots.iter().map(root).collect::<Vec<_>>(),
            declared
                .iter()
                .filter_map(|cut| cut.integer.auxiliary())
                .map(root)
                .collect::<Vec<_>>()
        );
        let shape = fixture.shape(log_t, &run.plans);
        if advised {
            let error = shape
                .err()
                .ok_or("admitted Zicclsm audit fixture on device")?;
            assert!(matches!(
                error.downcast_ref::<ContinuationPlanError>(),
                Some(ContinuationPlanError::Capability(CapabilityMiss::ZicclsmControl { configuration }))
                    if *configuration == RV64IM_ZICCLSM_XKECCAK
            ));
        } else {
            assert!(fits(&shape?).map_err(debug)?.bytes() < DEVICE_BYTES);
        }
        Ok(run)
    }

    // keep: (b) the T26 audit fixture must fit the 31 GiB arena after layout changes.
    #[test]
    fn continuation_audit_t26_fits_device() -> Result<(), Failure> {
        let mut output = Vec::new();
        budget(26, &mut output)?;
        let report: Value = serde_json::from_slice(&output)?;
        assert_eq!(report["fits"], true);
        let bytes = report["arena_bytes"].as_u64().ok_or("missing arena size")?;
        assert!(bytes <= 31 << 30);
        assert_eq!(report["m_record_domain_exponents"], json!([18, 16]));
        Ok(())
    }

    // keep: (d) the RV64IM audit composes both proofs and predicts each BitZ commitment.
    #[test]
    fn rv64im_scout_stream_runs_and_joins_on_cpu() -> Result<(), Failure> {
        let recorder = Recorder::default();
        for (log_t, roots) in [(MIN_LOG_T, 0), (17, CHUNKS as usize)] {
            let run = prove_declared_root(log_t, roots, &recorder, false)?;
            assert_eq!(run.chunks.len(), CHUNKS as usize);
            assert_eq!(run.certificates.len(), CHUNKS as usize - 1);
            assert!(run
                .plans
                .iter()
                .all(|cut| cut.families.has_integer_records()));
        }
        Ok(())
    }

    // keep: (b) the advised CPU proofs compose and retain their predicted roots despite device refusal.
    #[test]
    fn advised_scout_stream_runs_and_joins_on_cpu() -> Result<(), Failure> {
        let recorder = Recorder::default();
        let subscriber = tracing_subscriber::registry().with(recorder.clone());
        tracing::subscriber::with_default(subscriber, || {
            let run = prove_declared_root(MIN_LOG_T, 0, &recorder, true)?;
            assert_eq!(run.chunks.len(), CHUNKS as usize);
            assert_eq!(run.certificates.len(), CHUNKS as usize - 1);
            for (chunk, stage) in run
                .chunks
                .iter()
                .zip(["rv64i.advice.commit", "continuation.certificate.open"])
            {
                assert!(chunk.spans.iter().any(|span| span.name == stage));
            }
            Ok::<_, Failure>(())
        })?;
        let _ = prove_declared_root(17, CHUNKS as usize, &recorder, true)?;
        Ok(())
    }

    // keep: (b) standalone continuation diagnostic cuts share one run ID when BINARY_JOLT_VRAM_RUN is unset.
    #[test]
    fn continuation_cuts_share_one_run_id_without_env() -> Result<(), Failure> {
        use super::super::timing::SpanRecord;

        assert!(std::env::var_os("BINARY_JOLT_VRAM_RUN").is_none());
        let ctx =
            DiagnosticContext::resolve(HashSuite::Sha3_256, "continuations/rv64im/T10", 10, 7)?;
        assert!(ctx.run_id.starts_with("audit-"));
        let make_run = |worker: bool| {
            let mut spans = vec![
                SpanRecord {
                    seq: 0,
                    parent: None,
                    name: "audit.prove",
                    ms: 1.0,
                    start_ns: 1_000,
                    end_ns: 101_000,
                    thread_id: 1,
                    telemetry: DeviceTelemetry::default(),
                    exclusive: DeviceTelemetry::default(),
                    waits: 0,
                    bridge: None,
                },
                SpanRecord {
                    seq: 1,
                    parent: Some(0),
                    name: "continuation.seal",
                    ms: 1.0,
                    start_ns: 1_000,
                    end_ns: 101_000,
                    thread_id: 1,
                    telemetry: DeviceTelemetry::default(),
                    exclusive: DeviceTelemetry::default(),
                    waits: 0,
                    bridge: None,
                },
            ];
            if worker {
                spans.push(SpanRecord {
                    seq: 2,
                    parent: None,
                    name: audit_receipts::WORKER_SPAN,
                    ms: 0.5,
                    start_ns: 10_000,
                    end_ns: 60_000,
                    thread_id: 2,
                    telemetry: DeviceTelemetry::default(),
                    exclusive: DeviceTelemetry::default(),
                    waits: 0,
                    bridge: None,
                });
            }
            Run {
                bytes: Vec::new(),
                total_ms: 1.0,
                wall_ns: 1_000..101_000,
                telemetry: DeviceTelemetry::default(),
                spans,
                router_timings: Vec::new(),
                router_plan: None,
                root: Some(0),
                sparse_members: 0,
                hosted_integer_records: false,
                committed_join: false,
            }
        };
        let mut rows = Vec::new();
        let mut failures = Vec::new();
        for index in 0..CHUNKS as usize {
            let run = make_run(index > 0);
            let proof = ProofExecution {
                session: 7,
                proof: index,
                cut: Some(u32::try_from(index)?),
                scope: None,
                integer: false,
                image: index == 0,
                diagnostic: true,
                events: Vec::new(),
            };
            let (cut_rows, cut_failures) = ctx.cut_receipts(index, &proof, &run, &run, false)?;
            rows.extend(cut_rows);
            failures.extend(cut_failures);
        }
        assert!(failures.is_empty(), "{failures:?}");
        let summaries: Vec<&Value> = rows
            .iter()
            .filter(|row| row["kind"] == "exclusive_summary")
            .collect();
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0]["run"], json!(ctx.run_id));
        assert_eq!(summaries[1]["run"], summaries[0]["run"]);
        assert_eq!(summaries[0]["sha"], summaries[1]["sha"]);
        assert_eq!(
            (
                &summaries[0]["cut"],
                &summaries[0]["role"],
                &summaries[1]["cut"],
                &summaries[1]["role"]
            ),
            (&json!(0), &json!("first"), &json!(1), &json!("last"))
        );
        Ok(())
    }

    // keep: (a) tiled ingress scales with trace size while other launches stay under LAUNCH_BOUND.
    #[test]
    fn submission_bounds_scale_ingress_with_tiles() {
        assert_eq!(ingress_launch_bound(10, 10, 64 << 10), 0);
        assert_eq!(ingress_launch_bound(18, 18, 512 << 10), 16);
        assert_eq!(ingress_launch_bound(26, 26, 128 << 20), 72);
        let check = |counts, bound| {
            let mut failures = Vec::new();
            check_submission_counts("t26", counts, bound, &mut failures);
            failures.len()
        };
        assert_eq!(check((284, 37, 64), 72), 0);
        assert_eq!(check((271, 47, 36), 72), 0);
        assert_eq!(check((284, 37, 73), 72), 1);
        assert_eq!(check((301, 37, 64), 72), 1);
    }
}
