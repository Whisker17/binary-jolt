use std::{
    collections::VecDeque,
    env,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

use binary_jolt_cuda::{
    continuation_plan::{AdvisedCut, AdvisedWhirPlan, ExpansionCounts, SNAPSHOT_SLOTS},
    device_configuration_capability, CudaBackend, CudaSession, MemoryWork, DEVICE_BYTES,
};
use binary_jolt_prover::prover::{CpuBackend, ProverPreprocessing};
use binary_jolt_recursion::{BlockChunkTiming, BlockChunkWire, BlockChunksRequest, PipelineResult};
use binary_jolt_verifier::{
    admission::Admission, advice::AdviceRegion, statement::TraceExponent, whir::WhirBits,
};
use serde_json::{json, Value};

use super::{check_output, chunk_geometry, chunk_proof, matches_output, RESULT_BYTES};

const GIB: f64 = (1_u64 << 30) as f64;

pub(super) fn run(
    request: BlockChunksRequest<'_>,
    admission: &Admission,
    expected: Option<&[u8; RESULT_BYTES]>,
    proving: bool,
    strict: bool,
    verify_parity: bool,
) -> PipelineResult<()> {
    if strict {
        device_configuration_capability(request.configuration)?;
    }
    let mut cuts = Vec::new();
    let mut records = Vec::new();
    let mut advice_region = None;
    let advice_bytes = u64::try_from(request.advice.len())?;
    let trace = TraceExponent::try_from(u64::from(request.log_T))?;
    let scout = BlockChunksRequest {
        program: request.program.clone(),
        advice: request.advice,
        memory: request.memory,
        configuration: request.configuration,
        log_T: request.log_T,
        expected_output: Vec::new(),
        ram_exponents: request.ram_exponents,
    };
    let (execution, elapsed, preprocessing) =
        scout.scout_chunks_with_preprocessing(admission, |prep, statement, cut| {
            if advice_region.is_none() {
                advice_region = Some(AdviceRegion::new(
                    &statement.device.memory_layout,
                    advice_bytes,
                )?);
            }
            let families = cut.family_descriptor(prep, statement, trace)?;
            let expansion = ExpansionCounts::native_rv64im_bound(
                &families,
                cut.admitted_rows(),
                cut.is_terminal(),
            )?;
            let shape = AdvisedCut::new(&families, cut.snapshot_out_log_words()?)?;
            let mut record = chunk_geometry(prep.bytecode().log_K(), cut)?;
            record["log_committed_rows"] = json!(shape.log_rows());
            record["log_m_record_domain"] = json!(shape.record_domain());
            record["log_bitz_aux_rows"] = json!(shape.auxiliary_log_rows());
            record["expansion_tape_words_bound"] = json!(expansion.tape_words);
            record["expansion_patches_bound"] = json!(expansion.patches);
            records.push((record, expansion));
            cuts.push(shape);
            Ok(())
        })?;
    let output_matches_expected =
        expected.map(|expected| matches_output(&execution.device.outputs, expected));
    check_output(output_matches_expected)?;
    let plan = AdvisedWhirPlan::new(
        request.log_T,
        &preprocessing,
        advice_region.ok_or("admitted scout produced no cuts")?,
        &cuts,
    );
    let plan = match plan {
        Ok(plan) => plan,
        Err(error) => {
            for (record, _) in records {
                println!("{record}");
            }
            println!(
                "{}",
                json!({
                    "event": "block_plan",
                    "fits": false,
                    "strict_fit": false,
                    "chunks": cuts.len(),
                    "device_budget_bytes": DEVICE_BYTES,
                    "error": error.to_string(),
                })
            );
            return Err(error);
        }
    };
    // Host control consumes the CPU witness directly. This plan reserves no
    // device expansion tables, even when the scout reports a small bound.
    let expansion_limits = ExpansionCounts {
        tape_words: 0,
        patches: 0,
    };
    let mut expansion_fits = true;
    for (mut record, bound) in records {
        let fits = bound.fits(expansion_limits);
        expansion_fits &= fits;
        record["expansion_fits"] = json!(fits);
        record["expansion_tape_words_capacity"] = json!(expansion_limits.tape_words);
        record["expansion_patches_capacity"] = json!(expansion_limits.patches);
        record["planned_arena_bytes"] = json!(plan.arena_bytes);
        record["planned_arena_gib"] = json!(plan.arena_bytes as f64 / GIB);
        println!("{record}");
    }
    let mut host_stages = vec![
        "spartan.outer",
        "memory.read",
        "memory.image",
        "memory.value",
        "memory.bytecode",
        "router.slots",
        "router.cycles",
        "reduce.cycles",
    ];
    if cuts.iter().any(|cut| cut.record_domain().is_some()) {
        host_stages.push("BitZ arithmetic");
    }
    if cuts.iter().any(|cut| cut.auxiliary_log_rows().is_some()) {
        host_stages.push("BitZ auxiliary");
    }
    if !expansion_fits {
        host_stages.push("trace.expand");
    }
    println!(
        "{}",
        json!({
            "event": "block_plan",
            "fits": true,
            "configuration": request.configuration.mask(),
            "cuda_route": "advised_whir",
            "strict_fit": host_stages.is_empty(),
            "expansion_fits": expansion_fits,
            "chunks": cuts.len(),
            "cycles": execution.dimensions.trace_length,
            "trace_seconds": elapsed.as_secs_f64(),
            "output_matches_expected": output_matches_expected,
            "peak_planned_vram_mib": plan.arena_bytes as f64 / (1 << 20) as f64,
            "device_budget_bytes": DEVICE_BYTES,
            "planned_host_stages": host_stages,
            "snapshot_log_words": plan.snapshot_log_words,
            "snapshot_slots": plan.snapshot_log_words.map_or(0, |_| SNAPSHOT_SLOTS),
        })
    );
    if proving {
        if strict && !host_stages.is_empty() {
            return Err(format!(
                "strict GPU plan requires host stages: {}",
                host_stages.join(", ")
            )
            .into());
        }
        if execution.device.panic {
            return Err("an advised terminal chunk must end at a SUCCESS halt".into());
        }
        let mut request = request;
        request.expected_output = match expected {
            Some(expected) => expected_output_bytes(expected, &execution.device.outputs)?,
            None => execution.device.outputs,
        };
        return execute(
            request,
            admission,
            plan,
            &cuts,
            preprocessing,
            strict,
            verify_parity,
        );
    }
    Ok(())
}

fn expected_output_bytes(
    expected: &[u8; RESULT_BYTES],
    observed: &[u8],
) -> PipelineResult<Vec<u8>> {
    if !matches_output(observed, expected) {
        return Err("trace public I/O differs from statement".into());
    }
    let mut output = Vec::with_capacity(observed.len());
    output.extend_from_slice(expected);
    output.resize(observed.len(), 0);
    Ok(output)
}

fn open_marker_sink(path: &Path) -> PipelineResult<BufWriter<File>> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(BufWriter::new(File::create(path)?))
}

fn execute(
    request: BlockChunksRequest<'_>,
    admission: &Admission,
    plan: AdvisedWhirPlan,
    cuts: &[AdvisedCut],
    preprocessing: ProverPreprocessing<WhirBits>,
    strict: bool,
    verify_parity: bool,
) -> PipelineResult<()> {
    let mut baseline = if verify_parity {
        let baseline = cpu_baseline(&request, admission)?;
        if baseline.len() != cuts.len() {
            return Err("CPU baseline and CUDA scout produced different chunk counts".into());
        }
        Some(baseline)
    } else {
        None
    };
    let device = CudaBackend::new(0, plan.shape())?;
    let arena_bytes = device.arena_bytes();
    let proving = plan.session(&device)?;
    let session = proving.device_session();
    if !session.stage_image(&preprocessing) {
        return Err("the CUDA session could not stage the committed program image".into());
    }
    drop(preprocessing);
    let mut markers = env::var_os("BINARY_JOLT_MARKERS_OUT")
        .map(|path| open_marker_sink(Path::new(&path)))
        .transpose()?;
    let run_id = env::var("BINARY_JOLT_VRAM_RUN").unwrap_or_default();
    let started = Instant::now();
    let mut copies = session.telemetry();
    let mut bitz_runs = 0;
    let mut chunks = 0;
    let mut certificates_compared = 0;
    let observe = |timing: BlockChunkTiming, wire: BlockChunkWire<'_>| {
        let index = timing.index;
        let cut = cuts.get(index).ok_or("prover emitted an unplanned cut")?;
        let completed = index + 1;
        if timing.last != (completed == cuts.len()) {
            return Err("CUDA scout and prover ended on different cuts".into());
        }
        let mut record = chunk_proof(timing);
        if let Some(stage_ms) = record["stage_ms"].as_object_mut() {
            let _ = stage_ms.insert(
                "certificate_wire".into(),
                json!(timing.certificate_wire.map(|d| d.as_secs_f64() * 1e3)),
            );
            let _ = stage_ms.insert(
                "certificate_wait".into(),
                json!(timing.certificate_wait.map(|d| d.as_secs_f64() * 1e3)),
            );
        }
        let now = session.telemetry();
        let work = now.since(copies);
        copies = now;
        record["planned_arena_bytes"] = json!(arena_bytes);
        record["planned_arena_gib"] = json!(arena_bytes as f64 / GIB);
        // Under overlapped worker execution, deltas between publications span
        // neighbor cuts and must not be credited as the preceding cut's exclusive device time.
        record["telemetry_scope"] = json!("publication_window");
        record["publication_window_cuda"] = json!({
            "launches": work.launches,
            "graph_nodes": work.graph_nodes,
            "h2d_bytes": work.h2d_bytes,
            "d2h_bytes": work.d2h_bytes,
        });
        let fallbacks = session.memory_fallbacks();
        record["memory_fallbacks_total"] = memory_work(fallbacks);
        let device_work = session.device_work();
        let expansions = session.expansions();
        let resident_outer = session.resident_outer_runs();
        record["trace_device_runs_total"] = json!({
            "expand": expansions,
            "ingress": device_work.ingress,
            "commit": device_work.commits,
            "open": device_work.openings,
            "outer": device_work.outer,
            "resident_outer": resident_outer,
        });
        record["router_device_runs_total"] =
            json!([session.router_slots_work(), session.router_cycles_work()]);
        bitz_runs += usize::from(cut.record_domain().is_some());
        record["bitz_device_runs_total"] = json!(session.bitz_runs());
        record["reduce_cycles_device_runs_total"] = json!(session.reduce_cycles_work());
        let bytes_equal = if let Some(baseline) = &mut baseline {
            let cpu = baseline.pop_front().ok_or("missing CPU baseline chunk")?;
            let proof_bytes_equal = wire.proof == cpu.proof.as_ref();
            let certificate_bytes_equal = match (wire.certificate, cpu.certificate.as_deref()) {
                (None, None) => None,
                (gpu, cpu) => Some(gpu == cpu),
            };
            record["proof_bytes_equal"] = json!(proof_bytes_equal);
            record["certificate_bytes_equal"] = json!(certificate_bytes_equal);
            certificates_compared += usize::from(wire.certificate.is_some());
            proof_bytes_equal && certificate_bytes_equal != Some(false)
        } else {
            true
        };
        println!("{record}");
        if !bytes_equal {
            return Err(format!("chunk {index} differs from the canonical CPU baseline").into());
        }
        chunks += 1;
        Ok(())
    };
    request.prove_with_backend_markers(
        admission,
        &proving,
        &run_id,
        "rv64im_block_stress",
        "advised_whir",
        observe,
        |row| {
            if let Some(sink) = markers.as_mut() {
                writeln!(sink, "{row}")?;
                sink.flush()?;
            }
            if row["kind"] == "exclusive_summary" || row["kind"] == "runner_failure" {
                println!("{row}");
            }
            Ok(())
        },
    )?;
    check_drained_device_counters(
        cuts.len(),
        chunks,
        bitz_runs,
        strict,
        DrainedDeviceCounters::from_session(session),
    )?;
    let mut summary = json!({
        "event": "block_proof",
        "chunks": chunks,
        "prove_seconds": started.elapsed().as_secs_f64(),
        "peak_planned_vram_mib": arena_bytes as f64 / (1 << 20) as f64,
        "verified": true,
    });
    if let Some(baseline) = baseline {
        if !baseline.is_empty() {
            return Err("CUDA prover did not consume every CPU baseline chunk".into());
        }
        summary["proof_bytes_equal"] = json!(true);
        summary["certificate_bytes_equal"] = json!(true);
        summary["certificates_compared"] = json!(certificates_compared);
    }
    println!("{summary}");
    Ok(())
}

struct BaselineChunk {
    proof: Box<[u8]>,
    certificate: Option<Box<[u8]>>,
}

fn cpu_baseline(
    request: &BlockChunksRequest<'_>,
    admission: &Admission,
) -> PipelineResult<VecDeque<BaselineChunk>> {
    let cpu = BlockChunksRequest {
        program: request.program.clone(),
        expected_output: request.expected_output.clone(),
        ..*request
    };
    let mut chunks = VecDeque::new();
    cpu.prove_with_backend_wire(admission, &CpuBackend, |_, wire| {
        chunks.push_back(BaselineChunk {
            proof: wire.proof.into(),
            certificate: wire.certificate.map(Into::into),
        });
        Ok(())
    })?;
    Ok(chunks)
}

#[derive(Clone, Copy, Debug)]
struct DrainedDeviceCounters {
    fallbacks: MemoryWork,
    expansions: usize,
    ingress: usize,
    commits: usize,
    openings: usize,
    outer: usize,
    resident_outer: usize,
    router_slots: usize,
    router_cycles: usize,
    reduce_cycles: usize,
    bitz_runs: usize,
}

impl DrainedDeviceCounters {
    fn from_session(session: &CudaSession<'_>) -> Self {
        let device_work = session.device_work();
        Self {
            fallbacks: session.memory_fallbacks(),
            expansions: session.expansions(),
            ingress: device_work.ingress,
            commits: device_work.commits,
            openings: device_work.openings,
            outer: device_work.outer,
            resident_outer: session.resident_outer_runs(),
            router_slots: session.router_slots_work(),
            router_cycles: session.router_cycles_work(),
            reduce_cycles: session.reduce_cycles_work(),
            bitz_runs: session.bitz_runs(),
        }
    }
}

/// Cumulative session counters are checked only after draining because
/// `OverlappedStream` seals cut `N + 1` before publishing cut `N`.
fn check_drained_device_counters(
    expected_chunks: usize,
    published_chunks: usize,
    expected_bitz_runs: usize,
    strict: bool,
    counters: DrainedDeviceCounters,
) -> PipelineResult<()> {
    if published_chunks != expected_chunks {
        return Err("CUDA scout and prover produced different chunk counts".into());
    }
    if counters.ingress != expected_chunks
        || counters.commits != expected_chunks
        || counters.openings != expected_chunks
    {
        return Err(format!(
            "drained stream did not complete trace WHIR on CUDA ({}/{}/{} of {})",
            counters.ingress, counters.commits, counters.openings, expected_chunks
        )
        .into());
    }
    if strict
        && (counters.fallbacks != MemoryWork::default()
            || counters.expansions != expected_chunks
            || counters.outer != expected_chunks
            || counters.resident_outer != expected_chunks
            || counters.router_slots != expected_chunks
            || counters.router_cycles != expected_chunks
            || counters.reduce_cycles != expected_chunks
            || counters.bitz_runs != expected_bitz_runs)
    {
        return Err("drained stream used a host prover stage in strict GPU mode".into());
    }
    Ok(())
}

fn memory_work(work: MemoryWork) -> Value {
    json!({
        "read": work.read,
        "image": work.image,
        "value": work.value,
        "bytecode": work.bytecode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (e) expected output framing never substitutes mismatched observed scout bytes
    #[test]
    fn cuda_expected_output_preserves_caller_expectation() -> PipelineResult<()> {
        let expected = [9_u8; RESULT_BYTES];
        assert_eq!(expected_output_bytes(&expected, &expected)?, expected);
        let mut with_phase = expected.to_vec();
        with_phase.resize(RESULT_BYTES + 8, 0);
        assert_eq!(expected_output_bytes(&expected, &with_phase)?, with_phase);
        let mut wrong = with_phase.clone();
        wrong[0] ^= 1;
        assert!(expected_output_bytes(&expected, &wrong).is_err());
        let mut bad_phase = with_phase;
        bad_phase[RESULT_BYTES + 7] = 1;
        assert!(expected_output_bytes(&expected, &bad_phase).is_err());
        Ok(())
    }

    // keep: (b) post-drain counter check validates >=3-cut cumulative totals after overlapped publication
    #[test]
    fn drained_device_counters_validate_multi_cut_totals() -> PipelineResult<()> {
        let exact_3 = DrainedDeviceCounters {
            fallbacks: MemoryWork::default(),
            expansions: 3,
            ingress: 3,
            commits: 3,
            openings: 3,
            outer: 3,
            resident_outer: 3,
            router_slots: 3,
            router_cycles: 3,
            reduce_cycles: 3,
            bitz_runs: 2,
        };
        check_drained_device_counters(3, 3, 2, false, exact_3)?;
        check_drained_device_counters(3, 3, 2, true, exact_3)?;
        assert!(check_drained_device_counters(3, 2, 2, false, exact_3).is_err());
        let missing_open = DrainedDeviceCounters {
            openings: 2,
            ..exact_3
        };
        assert!(check_drained_device_counters(3, 3, 2, false, missing_open).is_err());
        let host_outer = DrainedDeviceCounters {
            outer: 2,
            ..exact_3
        };
        check_drained_device_counters(3, 3, 2, false, host_outer)?;
        assert!(check_drained_device_counters(3, 3, 2, true, host_outer).is_err());
        Ok(())
    }
}
