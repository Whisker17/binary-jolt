//! Measure or prove an advised pure-RV64IM block from external inputs.

#![expect(clippy::print_stdout, reason = "the stress runner emits JSON records")]
#![expect(
    clippy::print_stderr,
    reason = "preserve the admission or tracer error text"
)]
#![expect(non_snake_case, reason = "dimension names follow the cycle layout")]

use std::{fs, path::PathBuf, time::Instant};

use binary_jolt_arith::{family::capacity::RecordType, Addon, Configuration, LOG_T_MAX};
#[cfg(feature = "cuda")]
use binary_jolt_cuda::prefer_eager_module_loading;
use binary_jolt_isa::{AdmittedAdviceElf, DecodeMode};
use binary_jolt_prover::continuation::PlannedChunk;
use binary_jolt_prover::prover::{CpuBackend, ProvingBackend};
use binary_jolt_recursion::pin_host_allocator;
use binary_jolt_recursion::{
    BlockChunkTiming, BlockChunkWire, BlockChunksRequest, PipelineResult, ETHEREUM_BLOCK_MEMORY,
};
use binary_jolt_tracer::{segment::RecordDomains, BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_verifier::admission::{
    descriptor::rows::{continuation_advice_benchmark, RV64IM_ZICCLSM_XKECCAK},
    Admission, DescriptorPolicy,
};
use clap::Parser;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_program::execution::TraceInputs;
use rayon::ThreadPoolBuilder;
use serde_json::{json, Value};

#[cfg(feature = "cuda-plan")]
#[path = "rv64im_block_stress/cuda.rs"]
mod cuda;

const RESULT_BYTES: usize = 72;

fn guest_profile(source_only: bool) -> (MemoryConfig, Configuration) {
    if source_only {
        // The standalone guest fixes advice and output at 0x70000000 and 0x78000000.
        let memory = MemoryConfig {
            max_untrusted_advice_size: 128 << 20,
            ..ETHEREUM_BLOCK_MEMORY
        };
        (memory, Configuration::RV64I.with(Addon::M))
    } else {
        (ETHEREUM_BLOCK_MEMORY, RV64IM_ZICCLSM_XKECCAK)
    }
}

#[derive(Parser)]
struct Args {
    #[arg(long)]
    elf: PathBuf,
    /// Raw Jeth block container. The runner adds the guest's postcard framing.
    #[arg(long)]
    input: PathBuf,
    /// A 72-byte file containing the state root, block hash and little-endian gas used.
    #[arg(long)]
    expected_output: Option<PathBuf>,
    /// Scout the output, then prove and verify all chunks.
    #[arg(long, requires = "expected_output")]
    #[cfg_attr(
        all(feature = "cuda-plan", not(feature = "cuda")),
        arg(conflicts_with = "cuda")
    )]
    prove: bool,
    /// Run the source tracer without requesting continuation admission.
    #[arg(long, conflicts_with = "prove")]
    source_only: bool,
    /// Padded execution exponent for each admitted proof.
    #[arg(long, default_value_t = 26, value_parser = clap::value_parser!(u8).range(1..=i64::from(LOG_T_MAX)))]
    log_t: u8,
    /// Plan CUDA commitments with host control. CUDA builds also accept --prove.
    #[cfg(feature = "cuda-plan")]
    #[arg(long, conflicts_with = "source_only")]
    cuda: bool,
    /// Scout the block and check the CUDA plan without opening a device.
    #[cfg(feature = "cuda-plan")]
    #[arg(long, conflicts_with_all = ["source_only", "prove"])]
    plan_only: bool,
    /// Treat any host fallback in a CUDA prover stage as a run failure.
    #[cfg(feature = "cuda")]
    #[arg(long, requires_all = ["cuda", "prove"])]
    strict_gpu: bool,
    /// Compare every CUDA proof and seam certificate with a verified CPU baseline.
    #[cfg(feature = "cuda")]
    #[arg(long, requires_all = ["cuda", "prove"])]
    verify_parity: bool,
}

fn main() -> PipelineResult<()> {
    // SAFETY: first statement of `main` in a standalone binary with no
    // library-constructor threads, before spawning any thread or calling CUDA.
    let _ = unsafe { pin_host_allocator() };
    #[cfg(feature = "cuda")]
    {
        // SAFETY: before any thread or CUDA call; `pin_host_allocator` is single-threaded.
        let _ = unsafe { prefer_eager_module_loading() };
    }
    let args = Args::parse();
    ThreadPoolBuilder::new()
        .stack_size(16 << 20)
        .build_global()?;
    run(args, &CpuBackend).inspect_err(|error| eprintln!("{error}"))
}

fn run(args: Args, proving: &impl ProvingBackend) -> PipelineResult<()> {
    let input = fs::read(args.input)?;
    let advice = postcard::to_stdvec(input.as_slice())?;
    let expected_output = args
        .expected_output
        .map(|path| -> PipelineResult<[u8; RESULT_BYTES]> {
            fs::read(path)?
                .try_into()
                .map_err(|_| "expected root, hash and gas must use 72 bytes".into())
        })
        .transpose()?;
    let log_T = args.log_t;
    let (memory, configuration) = guest_profile(args.source_only);
    let mut request = BlockChunksRequest {
        program: fs::read(args.elf)?,
        advice: &advice,
        expected_output: Vec::new(),
        memory,
        configuration,
        log_T,
        ram_exponents: None,
    };
    println!(
        "{}",
        json!({"input_bytes": input.len(), "advice_bytes": advice.len(), "log_T": log_T})
    );
    if args.source_only {
        let _ = run_source(&request, expected_output.as_ref())?;
        return Ok(());
    }
    let row = continuation_advice_benchmark(request.configuration)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    #[cfg(feature = "cuda-plan")]
    if args.cuda || args.plan_only {
        #[cfg(feature = "cuda")]
        let (strict, parity) = (args.strict_gpu, args.verify_parity);
        #[cfg(not(feature = "cuda"))]
        let (strict, parity) = (false, false);
        return cuda::run(
            request,
            &admission,
            expected_output.as_ref(),
            args.prove,
            strict,
            parity,
        );
    }
    if args.prove {
        // Bind the exact output length before constructing the proof statement.
        let expected = expected_output
            .as_ref()
            .ok_or("--prove requires --expected-output")?;
        request.expected_output = run_source(&request, Some(expected))?;
        let summary = prove(request, &admission, proving, None, |timing, _| {
            println!("{}", chunk_proof(timing));
            Ok(())
        })?;
        println!("{summary}");
        return Ok(());
    }
    let mut chunks = 0;
    let (execution, elapsed) = request.scout_chunks(&admission, |log_K_bytecode, cut| {
        chunks += 1;
        println!("{}", chunk_geometry(log_K_bytecode, cut)?);
        Ok(())
    })?;
    let output = &execution.device.outputs;
    let output_matches_expected = expected_output
        .as_ref()
        .map(|expected| matches_output(output, expected));
    check_output(output_matches_expected)?;
    println!(
        "{}",
        json!({
            "cycles": execution.dimensions.trace_length,
            "chunks": chunks,
            "trace_seconds": elapsed.as_secs_f64(),
            "output_bytes": output.len(),
            "output_matches_expected": output_matches_expected,
        })
    );
    Ok(())
}

fn chunk_geometry(log_K_bytecode: usize, cut: &PlannedChunk) -> PipelineResult<Value> {
    let counts = cut.m_record_counts()?;
    Ok(json!({
        "event": "chunk_plan",
        "chunk": cut.index(),
        "cycles": cut.admitted_rows(),
        "log_K_bytecode": log_K_bytecode,
        "log_K_ram": cut.geometry().log_K_ram,
        "snapshot_out_log_words": cut.snapshot_out_log_words()?,
        "m_records": counts.iter().sum::<usize>(),
        "m_records_by_opcode": counts,
    }))
}

fn chunk_proof(timing: BlockChunkTiming) -> Value {
    json!({
        "event": "chunk_proof",
        "chunk": timing.index,
        "prove_ms": timing.prove.as_secs_f64() * 1e3,
        "stage_ms": {
            "seal": timing.prove.as_secs_f64() * 1e3,
            "proof_wire": timing.wire.as_secs_f64() * 1e3,
            "verify_receipt": timing.verify.as_secs_f64() * 1e3,
        },
        "verified": true,
    })
}

fn prove(
    request: BlockChunksRequest<'_>,
    admission: &Admission,
    backend: &impl ProvingBackend,
    arena_bytes: Option<u64>,
    mut observe: impl FnMut(BlockChunkTiming, BlockChunkWire<'_>) -> PipelineResult<()>,
) -> PipelineResult<Value> {
    let started = Instant::now();
    let mut chunks = 0;
    request.prove_with_backend_wire(admission, backend, |timing, wire| {
        observe(timing, wire)?;
        chunks += 1;
        Ok(())
    })?;
    Ok(json!({
        "event": "block_proof",
        "chunks": chunks,
        "prove_seconds": started.elapsed().as_secs_f64(),
        "peak_planned_vram_mib": arena_bytes.map(|bytes| bytes as f64 / (1 << 20) as f64),
        "verified": true,
    }))
}

fn matches_output(output: &[u8], expected: &[u8; RESULT_BYTES]) -> bool {
    output
        .strip_prefix(expected.as_slice())
        .is_some_and(|phase| phase.is_empty() || phase == [0; size_of::<u64>()])
}

fn check_output(matches: Option<bool>) -> PipelineResult<()> {
    if matches == Some(false) {
        return Err("trace public I/O differs from statement".into());
    }
    Ok(())
}

fn run_source(
    request: &BlockChunksRequest<'_>,
    expected_output: Option<&[u8; RESULT_BYTES]>,
) -> PipelineResult<Vec<u8>> {
    let profile = request.configuration.source_profile();
    let mode = DecodeMode::DataHoles;
    let admitted = AdmittedAdviceElf::decode(&request.program, request.memory, &profile, mode)?;
    let program = BinaryJoltProgram::from_elf_bytes_with_profile(request.program.clone(), profile);
    let inputs = TraceInputs::new(
        Vec::new(),
        request.advice.to_vec(),
        Vec::new(),
        admitted.memory_config(),
    );
    let domains = RecordDomains::new(Vec::new(), [0; RecordType::STRADDLE_CLASSES], 1)?;
    let tracer = SourceTracerBackend::default()
        .with_profile(profile)
        .with_decode_mode(mode)
        .with_program_end_limit(MemoryLayout::try_new(&admitted.memory_config())?.stack_end)
        .with_protected_words(admitted.protected_words().clone());
    let started = Instant::now();
    let mut scout = tracer.start_scout(&program, inputs, domains)?;
    let result = loop {
        match scout.next_segment() {
            Ok(Some(_)) => scout.clear_data(),
            Ok(None) => break Ok(()),
            Err(error) => break Err(error),
        }
    };
    let device = scout.device();
    let output_matches_expected =
        expected_output.map(|expected| matches_output(&device.outputs, expected));
    println!(
        "{}",
        json!({
            "source_rows": scout.dimensions().trace_length,
            "trace_seconds": started.elapsed().as_secs_f64(),
            "ends_in_halt": scout.dimensions().ends_in_halt,
            "panic": device.panic,
            "output_bytes": device.outputs.len(),
            "output_matches_expected": output_matches_expected,
        })
    );
    result?;
    if device.panic {
        return Err("source tracer reached a panic halt".into());
    }
    check_output(output_matches_expected)?;
    Ok(device.outputs.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    // keep: (b) a 72-byte expectation accepts either of the guest's documented output lengths
    #[test]
    fn stress_runner_accepts_both_output_lengths() -> PipelineResult<()> {
        let dir = tempfile::tempdir()?;
        let elf = dir.path().join("guest.elf");
        let input = dir.path().join("input.bin");
        let expected_output = dir.path().join("expected.bin");
        fs::write(&input, [])?;
        fs::write(&expected_output, [42_u64.to_le_bytes(); 9].concat())?;
        let modes = [(false, false, false), (true, false, false)];
        #[cfg(feature = "cuda-plan")]
        let modes = modes
            .into_iter()
            .chain([(false, true, false), (false, false, true)]);
        for (source_only, _plan_only, _cuda) in modes {
            let (memory, _) = guest_profile(source_only);
            let layout = MemoryLayout::try_new(&MemoryConfig {
                program_size: Some(0),
                ..memory
            })?;
            let output = u32::try_from(layout.output_start)?;
            assert_eq!(output & 0xfff, 0);
            for phase in [false, true] {
                let mut words = vec![output | 0xb7, 0x02a0_0113];
                // sd x2, offset(x1) for all nine result words.
                words.extend(
                    (0_u32..72)
                        .step_by(8)
                        .map(|offset| ((offset >> 5) << 25) | ((offset & 31) << 7) | 0x0020_b023),
                );
                if phase {
                    words.push(0x0400_b423); // sd x0, 72(x1)
                }
                words.push(0x0000_305b); // jolt.success
                fs::write(&elf, build_elf64(&words, &[], StrtabOrder::GnuLd))?;
                run(
                    Args {
                        elf: elf.clone(),
                        input: input.clone(),
                        expected_output: Some(expected_output.clone()),
                        prove: false,
                        source_only,
                        log_t: 26,
                        #[cfg(feature = "cuda-plan")]
                        cuda: _cuda,
                        #[cfg(feature = "cuda-plan")]
                        plan_only: _plan_only,
                        #[cfg(feature = "cuda")]
                        strict_gpu: false,
                        #[cfg(feature = "cuda")]
                        verify_parity: false,
                    },
                    &CpuBackend,
                )?;
            }
        }
        Ok(())
    }

    // keep: (e) strict execution refuses host control before tracing or opening a device.
    #[cfg(feature = "cuda-plan")]
    #[test]
    fn strict_cuda_refuses_zicclsm_control() -> PipelineResult<()> {
        use binary_jolt_cuda::CapabilityMiss;

        let (memory, configuration) = guest_profile(false);
        let row = continuation_advice_benchmark(configuration)?;
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
        let request = BlockChunksRequest {
            program: Vec::new(),
            advice: &[],
            expected_output: Vec::new(),
            memory,
            configuration,
            log_T: 26,
            ram_exponents: None,
        };
        let error = cuda::run(request, &admission, None, true, true, false)
            .err()
            .ok_or("strict GPU execution accepted host control")?;
        assert_eq!(
            error.downcast_ref::<CapabilityMiss>(),
            Some(&CapabilityMiss::ZicclsmControl { configuration })
        );
        Ok(())
    }

    // keep: (e) an optional phase word cannot hide differing public output bytes
    #[test]
    fn output_comparison_rejects_mismatches() {
        let expected = [42; RESULT_BYTES];
        assert!(!matches_output(&[42; RESULT_BYTES - 1], &expected));
        assert!(!matches_output(&[43; RESULT_BYTES], &expected));
        let mut output = expected.to_vec();
        output.push(0);
        assert!(!matches_output(&output, &expected));
        output.resize(RESULT_BYTES + 9, 0);
        assert!(!matches_output(&output, &expected));
        output.truncate(RESULT_BYTES + 7);
        output.push(1);
        assert!(!matches_output(&output, &expected));
    }

    // keep: (a) --cuda selects planning and unavailable or conflicting modes are rejected
    #[test]
    fn cuda_cli_requires_a_compatible_build_and_mode() {
        const PROVE: [&str; 3] = ["--prove", "--expected-output", "expected"];
        let base = ["stress", "--elf", "guest", "--input", "block"];
        let proves =
            |flags: &[&str]| Args::try_parse_from(base.iter().chain(flags).chain(&PROVE)).is_ok();
        let plans = |flags: &[&str]| Args::try_parse_from(base.iter().chain(flags)).is_ok();
        assert_eq!(plans(&["--cuda"]), cfg!(feature = "cuda-plan"));
        for flag in [
            "--source-only",
            "--prove",
            "--strict-gpu",
            "--verify-parity",
        ] {
            assert!(!plans(&["--cuda", flag]), "--cuda {flag}");
        }
        let cuda = cfg!(feature = "cuda");
        assert_eq!(proves(&["--cuda"]), cuda);
        assert_eq!(proves(&["--cuda", "--strict-gpu"]), cuda);
        assert_eq!(proves(&["--cuda", "--verify-parity"]), cuda);
        assert!(!proves(&["--verify-parity"]));
    }
}
