#![expect(
    unexpected_cfgs,
    reason = "shared continuation bench support gates prover-only trace-timing and continuation-heap features"
)]

#[path = "../../binary-jolt-prover/benches/support/continuation/cpu.rs"]
mod continuation_cpu;
#[path = "../../binary-jolt-prover/benches/support/continuation/stream.rs"]
mod continuation_stream;
#[path = "../../binary-jolt-prover/benches/support/ethblock/config.rs"]
#[expect(
    dead_code,
    reason = "the Keccak source profile is used by trace-timing diagnostics"
)]
mod ethblock_config;

use binary_jolt_cuda::{
    continuation_plan::{AdvisedCut, NativeContinuationPlan, NativeOracles},
    device::vram_summary,
    CapabilityMiss, CudaSession, DeviceTelemetry, DeviceWork, MemoryWork, WarmPool,
};
use binary_jolt_prover::{
    continuation::{handoff, PlannedChunk},
    prover::ProvingBackend,
};
use binary_jolt_tracer::BinaryJoltProgram;
use binary_jolt_verifier::continuation::Continuation;
use common::jolt_device::MemoryLayout;
use continuation_cpu::{allocator::CountingAllocator, emit, Device, Options};
use continuation_stream::{
    producer::{check_scout_device, start_scout},
    resources, BenchResult, CudaStreamOutcome, CudaStreamRequest, PreparedChunk, PreparedCut,
    StreamDevice, TraceSummary,
};
use jolt_program::execution::TraceInputs;
use serde_json::{json, Value};
use std::{
    env,
    error::Error,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::sync_channel,
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

struct CudaDevice;

impl StreamDevice for CudaDevice {
    fn check_options(&self, options: &Options) -> BenchResult<()> {
        if options.device != Device::Cuda {
            return Ok(());
        }
        NativeContinuationPlan::check_configuration(options.configuration)?;
        if options.elf.is_empty() {
            return Err(CapabilityMiss::Continuation.into());
        }
        if options.untrusted_advice || options.scoped_row {
            return Err(
                "CUDA native continuation benchmark does not support --untrusted-advice or --scoped-row"
                    .into(),
            );
        }
        if options.sample_chunks.is_some() {
            return Err(
                "CUDA native continuation benchmark does not support --sample-chunks or --window-chunks"
                    .into(),
            );
        }
        Ok(())
    }

    fn prove_cuda(&self, request: CudaStreamRequest<'_, '_, '_>) -> BenchResult<CudaStreamOutcome> {
        let CudaStreamRequest {
            options,
            preprocessing,
            statement,
            setup,
            config,
            decode,
            elf,
            input,
            process_start,
            output,
        } = request;
        NativeOracles::check_program(preprocessing)?;
        let max_log_words = max_snapshot_log_words(&statement.device.memory_layout)?;
        let scout_builder = setup.builder()?;
        let counters = scout_builder.counters();
        let cutter = scout_builder.into_scout_cutter()?.with_chunk0_streaming();

        let bytecode = preprocessing.bytecode();
        let source = BinaryJoltProgram::from_elf_bytes_with_profile(
            elf,
            bytecode.configuration().source_profile(),
        );
        let log_t = setup.log_t;
        let cap = output.cap;
        let _ = output.spans.take(None);

        let cancel = Arc::new(AtomicBool::new(false));
        let cutter = cutter.with_cancel(Arc::clone(&cancel));
        let (cuts, received) = sync_channel::<PlannedChunk>(1);
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let request_telemetry_start = DeviceTelemetry::now();
        let scout_s = 0.0_f64;

        let run = thread::scope(|scope| -> BenchResult<StreamRun> {
            struct CancelOnDrop(Arc<AtomicBool>);
            impl Drop for CancelOnDrop {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Release);
                }
            }
            let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));

            let scout_dispatch = dispatch.clone();
            let scout_handle = scope.spawn(move || {
                tracing::dispatcher::with_default(&scout_dispatch, || -> BenchResult<bool> {
                    let execution = cutter.plan_execution(
                        |domains, image| {
                            start_scout(
                                &source,
                                bytecode,
                                decode,
                                None,
                                TraceInputs::new(input, Vec::new(), Vec::new(), config),
                                domains,
                                image,
                            )
                        },
                        |scout| check_scout_device(&statement.device, scout.device(), false),
                        |cut| -> BenchResult<bool> {
                            let index = cut.index();
                            if index >= cap {
                                return Err(
                                    "execution exceeds requested chunk count; reduce input scale"
                                        .into(),
                                );
                            }
                            let stop = !cut.is_terminal()
                                && !options.complete
                                && options
                                    .chunks
                                    .is_some_and(|limit| index.checked_add(1) == Some(limit));
                            tracing::info_span!("continuation.trace_wait", chunk = index)
                                .in_scope(|| {
                                    cuts.send(cut).map_err(|_| "chunk assembler stopped")
                                })?;
                            Ok(!stop)
                        },
                    )?;
                    drop(cuts);
                    Ok(execution.is_none())
                })
            });

            // Open the CUDA context, streams, events, pinned slabs, and oracle
            // session while the scout thread traces chunk 0.
            let cuda_setup_start = Instant::now();
            let warmup_res = (|| -> BenchResult<(WarmPool, NativeOracles)> {
                let warm = WarmPool::for_log_t(0, options.log_T)?;
                let oracles = NativeOracles::new(preprocessing, max_log_words)?;
                Ok((warm, oracles))
            })();
            let (warm, oracles) = match warmup_res {
                Ok(pair) => pair,
                Err(error) => {
                    cancel.store(true, Ordering::Release);
                    drop(received);
                    let _ = scout_handle.join();
                    return Err(error);
                }
            };
            let stream = match oracles.stream(warm) {
                Ok(stream) => stream,
                Err(error) => {
                    cancel.store(true, Ordering::Release);
                    drop(received);
                    let _ = scout_handle.join();
                    return Err(error.into());
                }
            };
            let warmup_s = cuda_setup_start.elapsed().as_secs_f64();
            let mut cuda_setup_s = warmup_s;

            let stream_ref = &stream;
            let spans = output.spans.clone();
            let mut previous_telemetry = request_telemetry_start;
            let mut total_work = SessionWork::default();
            let mut proved = 0_usize;
            let mut host_setup_emitted = false;

            // Joining the dropper requires both the assembler and sealer to release their senders.
            let mut dropper = None;
            let handoff_result = (|| -> BenchResult<(usize, f64)> {
                let prover = setup
                    .builder()?
                    .into_prover_with_backend(setup.backend, stream_ref.oracles())?;
                let (builder, mut sealer) = prover.into_overlapped_parts_with_capacity(2);
                if stream_ref.oracles().continuation_snapshots().is_some() {
                    dropper = Some(sealer.spawn_dropper()?);
                }
                let (_, mut assembler) = builder.into_scout_stages()?;

                let res = handoff::run(
                    move |send| -> BenchResult<(usize, f64)> {
                        tracing::dispatcher::with_default(&dispatch, || {
                            let mut cycles = 0_usize;
                            let mut wait_s = 0.0_f64;
                            let mut last = Instant::now();
                            for planned in received {
                                let index = planned.index();
                                let rows = planned.admitted_rows();
                                let role = planned.geometry().role;
                                cycles = cycles.checked_add(rows).ok_or("trace length overflow")?;
                                let prepare =
                                    tracing::info_span!("continuation.prepare", chunk = index)
                                        .entered();
                                let families =
                                    planned.family_descriptor(preprocessing, statement, log_t)?;
                                let snapshot = planned.snapshot_out_log_words()?;
                                let descriptor = AdvisedCut::new(&families, snapshot).map_err(
                                    |error| -> Box<dyn Error + Send + Sync> {
                                        error.to_string().into()
                                    },
                                )?;
                                stream_ref.prepare_snapshot_slots(role, &descriptor)?;
                                let boundary_replays = planned.boundary_replays();
                                let plan_dispatch = tracing::dispatcher::get_default(Clone::clone);
                                let (cut_plan, chunk) =
                                    thread::scope(|plan_scope| -> BenchResult<_> {
                                        let plan_handle = plan_scope.spawn(move || {
                                            tracing::dispatcher::with_default(
                                                &plan_dispatch,
                                                || {
                                                    let _span = tracing::info_span!(
                                                        "continuation.cut.plan",
                                                        chunk = index
                                                    )
                                                    .entered();
                                                    stream_ref.plan_cut(
                                                        preprocessing,
                                                        log_t.get(),
                                                        index,
                                                        role,
                                                        &descriptor,
                                                    )
                                                },
                                            )
                                        });
                                        let assembled = assembler.assemble_planned(planned, || {});
                                        let planned_cut = plan_handle.join().map_err(
                                            |_| -> Box<dyn Error + Send + Sync> {
                                                "cut planning thread panicked".into()
                                            },
                                        )?;
                                        Ok((planned_cut?, assembled?))
                                    })?;
                                cut_plan.prepare_expansion(chunk.witness());
                                drop(prepare);
                                let mut phases = spans.take(Some(index));
                                let _ = phases.insert(
                                    format!("{index}:boundary_replayed_segments"),
                                    boundary_replays as f64,
                                );
                                let host_s = phases
                                    .iter()
                                    .filter(|(key, _)| key.ends_with(":continuation.chunk"))
                                    .map(|(_, value)| value)
                                    .sum::<f64>();
                                let trace_s = excluding_build(last.elapsed(), host_s)?;
                                let prepared = PreparedCut::Assembled(Box::new(PreparedChunk {
                                    chunk,
                                    spans: phases,
                                    trace_s,
                                    cycles: rows,
                                }));
                                let wait = Instant::now();
                                send((cut_plan, prepared))?;
                                wait_s += wait.elapsed().as_secs_f64();
                                last = Instant::now();
                            }
                            Ok((cycles, wait_s))
                        })
                    },
                    |(cut_plan, prepared)| -> BenchResult<()> {
                        let PreparedChunk {
                            chunk,
                            spans,
                            trace_s,
                            cycles,
                        } = match prepared {
                            PreparedCut::Assembled(chunk) => *chunk,
                            PreparedCut::Skipped { .. } => {
                                return Err(
                                    "CUDA continuation benchmark does not support skipped cuts"
                                        .into(),
                                );
                            }
                        };
                        let index = chunk
                            .statement()
                            .continuation
                            .as_ref()
                            .map_or(0, Continuation::index)
                            as usize;
                        let _consume =
                            tracing::info_span!("continuation.consume", chunk = index).entered();
                        if index >= output.cap {
                            return Err(
                                "execution exceeds requested chunk count; reduce input scale"
                                    .into(),
                            );
                        }
                        if options.memory_spans {
                            resources::record_cycles(index, cycles, chunk.witness())?;
                        }
                        let cut_setup_start = (!host_setup_emitted).then(Instant::now);
                        let mut started = Instant::now();
                        let (proof, delta_work) = stream_ref.with_cut(
                            cut_plan,
                            preprocessing,
                            |session, arena_bytes| -> BenchResult<_> {
                                if !host_setup_emitted {
                                    if let Some(t0) = cut_setup_start {
                                        cuda_setup_s = warmup_s + t0.elapsed().as_secs_f64();
                                    }
                                    emit(json!({
                                        "kind": "host_setup",
                                        "setup_s": process_start.elapsed().as_secs_f64(),
                                        "scout_s": scout_s,
                                        "cuda_setup_s": cuda_setup_s,
                                        "planned_arena_bytes": arena_bytes,
                                    }))?;
                                    host_setup_emitted = true;
                                    started = Instant::now();
                                }
                                let proof = sealer.with_cut_backend(session, |cut| {
                                    cut.prove_assembled(chunk, None)?.finish()
                                })?;
                                let cut_work = SessionWork::sample(session);
                                Ok((proof, cut_work))
                            },
                        )??;
                        let now_telemetry = DeviceTelemetry::now();
                        let delta_telemetry = now_telemetry.since(previous_telemetry);
                        previous_telemetry = now_telemetry;
                        total_work = total_work.plus(delta_work);
                        let chunk_device = chunk_telemetry_json(delta_telemetry, delta_work);
                        let prepared =
                            output.prepared_metrics(spans, trace_s, started, Some(chunk_device))?;
                        output.record(proof, cycles, prepared, None)?;
                        proved += 1;
                        Ok(())
                    },
                );
                drop(sealer);
                res
            })();

            if handoff_result.is_err() {
                cancel.store(true, Ordering::Release);
            }
            drop(dropper);
            let scout_result = scout_handle
                .join()
                .map_err(|_| -> Box<dyn Error + Send + Sync> { "source scout panicked".into() })?;
            let max_arena_bytes = stream.max_arena_bytes();
            let replans = stream.replans();
            let arena_grows = stream.arena_grows();
            let (warm, stream_status) = stream.finish();
            let warm_status = warm.finish();
            let oracles_status = oracles.finish();

            let (cycles, wait_s) = handoff_result?;
            let stopped = scout_result?;
            stream_status?;
            warm_status?;
            oracles_status?;
            Ok(StreamRun {
                summary: TraceSummary {
                    cycles,
                    stopped,
                    wait_s,
                    symbol_census: Value::Null,
                },
                proved,
                total_work,
                max_arena_bytes,
                replans,
                arena_grows,
                cuda_setup_s,
            })
        })?;

        if run.proved == 0 {
            return Err("scout produced zero cuts".into());
        }
        if run.total_work.memory_fallbacks != MemoryWork::default() {
            return Err(format!(
                "CUDA session recorded CPU memory fallbacks: {:?}",
                run.total_work.memory_fallbacks
            )
            .into());
        }
        if run.total_work.trace.commits < run.proved
            || run.total_work.trace.openings < run.proved
            || run.total_work.trace.outer < run.proved
        {
            return Err(format!(
                "CUDA session did not execute all {} chunks on device: {:?}",
                run.proved, run.total_work.trace
            )
            .into());
        }
        let telemetry = total_telemetry_json(RunTelemetry {
            arena_bytes: run.max_arena_bytes,
            replans: run.replans,
            arena_grows: run.arena_grows,
            scout_s,
            cuda_setup_s: run.cuda_setup_s,
            telemetry: DeviceTelemetry::now().since(request_telemetry_start),
            work: run.total_work,
        });
        Ok(CudaStreamOutcome {
            summary: run.summary,
            counters,
            telemetry,
        })
    }
}

struct StreamRun {
    summary: TraceSummary,
    proved: usize,
    total_work: SessionWork,
    max_arena_bytes: u64,
    replans: usize,
    arena_grows: usize,
    cuda_setup_s: f64,
}

fn max_snapshot_log_words(layout: &MemoryLayout) -> BenchResult<u8> {
    let words = layout.max_ram_k()?;
    let size = words
        .max(32)
        .checked_next_power_of_two()
        .ok_or("memory layout exceeds snapshot word limit")?;
    let log_words = u8::try_from(size.ilog2())?;
    if !(5..=31).contains(&log_words) {
        return Err(format!("snapshot exponent {log_words} outside supported range 5..=31").into());
    }
    Ok(log_words)
}

fn excluding_build(interval: Duration, host_s: f64) -> BenchResult<f64> {
    let host = Duration::try_from_secs_f64(host_s)
        .map_err(|e| format!("host build time {host_s} s is not a duration: {e}"))?;
    Ok(interval.saturating_sub(host).as_secs_f64())
}

#[derive(Clone, Copy, Debug, Default)]
struct SessionWork {
    trace: DeviceWork,
    memory: MemoryWork,
    memory_fallbacks: MemoryWork,
    expansions: usize,
    resident_outer: usize,
    router_slots: usize,
    router_cycles: usize,
    reduce_cycles: usize,
    bitz: usize,
}

impl SessionWork {
    fn sample(session: &CudaSession<'_>) -> Self {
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

    fn plus(self, other: Self) -> Self {
        let memory_plus = |a: MemoryWork, b: MemoryWork| MemoryWork {
            read: a.read + b.read,
            image: a.image + b.image,
            value: a.value + b.value,
            bytecode: a.bytecode + b.bytecode,
        };
        Self {
            trace: DeviceWork {
                ingress: self.trace.ingress + other.trace.ingress,
                commits: self.trace.commits + other.trace.commits,
                openings: self.trace.openings + other.trace.openings,
                outer: self.trace.outer + other.trace.outer,
            },
            memory: memory_plus(self.memory, other.memory),
            memory_fallbacks: memory_plus(self.memory_fallbacks, other.memory_fallbacks),
            expansions: self.expansions + other.expansions,
            resident_outer: self.resident_outer + other.resident_outer,
            router_slots: self.router_slots + other.router_slots,
            router_cycles: self.router_cycles + other.router_cycles,
            reduce_cycles: self.reduce_cycles + other.reduce_cycles,
            bitz: self.bitz + other.bitz,
        }
    }
}

fn work_json(work: SessionWork) -> Value {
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

fn memory_json(work: MemoryWork) -> Value {
    json!({
        "read": work.read,
        "image": work.image,
        "value": work.value,
        "bytecode": work.bytecode,
    })
}

fn chunk_telemetry_json(telemetry: DeviceTelemetry, work: SessionWork) -> Value {
    json!({
        "scope": "publication_window",
        "launches": telemetry.launches,
        "graph_nodes": telemetry.graph_nodes,
        "h2d_bytes": telemetry.h2d_bytes,
        "d2h_bytes": telemetry.d2h_bytes,
        "device_work": work_json(work),
        "memory_work": memory_json(work.memory),
        "memory_fallbacks": memory_json(work.memory_fallbacks),
    })
}

struct RunTelemetry {
    arena_bytes: u64,
    replans: usize,
    arena_grows: usize,
    scout_s: f64,
    cuda_setup_s: f64,
    telemetry: DeviceTelemetry,
    work: SessionWork,
}

fn total_telemetry_json(run: RunTelemetry) -> Value {
    let RunTelemetry {
        arena_bytes,
        replans,
        arena_grows,
        scout_s,
        cuda_setup_s,
        telemetry,
        work,
    } = run;
    let vram = vram_summary().map(|summary| {
        json!({
            "baseline_used_bytes": summary.baseline_used_bytes,
            "peak_live_arena_bytes": summary.peak_live_arena_bytes,
            "max_used_bytes": summary.max_used_bytes,
            "max_out_of_arena_bytes": summary.max_out_of_arena_bytes,
            "vram_samples": summary.vram_samples,
        })
    });
    json!({
        "planned_arena_bytes": arena_bytes,
        "replans": replans,
        "arena_grows": arena_grows,
        "scout_s": scout_s,
        "cuda_setup_s": cuda_setup_s,
        "launches": telemetry.launches,
        "graph_nodes": telemetry.graph_nodes,
        "h2d_bytes": telemetry.h2d_bytes,
        "d2h_bytes": telemetry.d2h_bytes,
        "whir_interleaves": telemetry.whir_interleaves,
        "whir_fold_export_d2h": telemetry.whir_fold_export_d2h,
        "whir_terminal_d2h": telemetry.whir_terminal_d2h,
        "whir_level_zero_rounds": telemetry.whir_level_zero_rounds,
        "whir_query_waits": telemetry.whir_query_waits,
        "whir_scalar_windows": telemetry.whir_scalar_windows,
        "whir_query_d2h": telemetry.whir_query_d2h,
        "auxiliary_rows_h2d": telemetry.auxiliary_rows_h2d,
        "static_rows_h2d": telemetry.static_rows_h2d,
        "device_work": work_json(work),
        "memory_work": memory_json(work.memory),
        "memory_fallbacks": memory_json(work.memory_fallbacks),
        "vram": vram,
    })
}

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    if env::args().any(|arg| arg == "--stream") {
        return continuation_stream::run_with_device(&CudaDevice);
    }
    continuation_cpu::run()
}
