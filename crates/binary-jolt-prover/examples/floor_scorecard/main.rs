//! Unified floor-optimization benchmark driver.
//!
//! Runs built-in in-repo guests, exact generated RV64I/RV64IM kernels, or external
//! ELF workloads, verifies every proof, and emits one machine-readable JSON record
//! containing wall times, `ri_instructions`, peak RSS, per-phase RSS/instruction
//! deltas, and the protocol-derived Rule 6 intrinsic live-state breakdown.
//!
//! `cargo run --release -p binary-jolt-prover --features arch,test-utils,profiling --example floor_scorecard -- --list`
//! `... -- --workload fibonacci --threads 12 --iterations 200`
//! `... -- --elf path/to/guest.elf --input path/to/input.bin --config rv64im-zicclsm-xkeccak --threads 12`
//! `... -- --elf jeth-xbigint.elf --eth-memory --config rv64im-all-xbigint --advice input.bin --expected expected.bin`
//! `--verify-threads N` defaults to the prover thread count. `--admission release`
//! requires certificate coverage for the registered descriptor; `descriptor_row` in the
//! record names it.
//! `--no-profile` times the proof without the span profiler, which samples process counters at
//! every stage transition; the record then has no per-stage phases.
//! With `--eth-memory`, pass the unframed JEF input and the 72-byte block result as for `prove_block --flat`.

#![expect(
    non_snake_case,
    clippy::print_stdout,
    reason = "protocol dimensions use mathematical names and the driver emits one JSON record"
)]

#[expect(dead_code, reason = "only a subset of RV64I encodings is used")]
#[path = "../../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[path = "../../tests/support/standard_programs.rs"]
mod standard_programs;
mod synthetic;
mod workloads;

use std::error::Error;

pub(crate) type DynResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

fn main() -> DynResult<()> {
    driver::run()
}

mod driver {
    use crate::{
        workloads::{build_spec, WorkloadSpec, BUILTINS},
        DynResult,
    };
    use binary_jolt_arith::{BitsRow, Configuration, CycleFacts};
    use binary_jolt_isa::{DecodeMode, PortFixture};
    use binary_jolt_prover::{
        backend::BinaryJoltBackend,
        optimized::source::SourcePreparation,
        plane::BinaryJoltWitness,
        profiling::{diff_opt, sample_proc, Metrics, SpanProfiler, KIB},
        prover::{prove_owned, prove_with_untrusted_advice_in, CpuBackend, ProverPreprocessing},
    };
    use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution, Program};
    use binary_jolt_tracer::SourceTracerBackend;
    use binary_jolt_verifier::{
        admission::{
            descriptor::{
                rows::{self, RV64IM_ALL_XBIGINT},
                ContinuationScope, RegistrationDescriptor,
            },
            Admission, AdmissionError, DescriptorPolicy,
        },
        advice::AdviceRegion,
        commitment::BitsGeometry,
        program::{MachineConfig, ProgramMode},
        statement::{CheckedInputs, Statement, TraceExponent},
        verifier::{verify, ByteAdmission, Single, VerifyRequest},
        whir::{params::TraceContext, WhirBits},
    };
    use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryLayout};
    use jolt_program::execution::{JoltProgram, TraceInputs, TraceOutput};
    use rayon::ThreadPoolBuilder;
    use serde_json::{json, Value};
    use std::{env, mem::size_of, path::PathBuf, time::Instant};

    const F128_BYTES: u64 = 16;
    const MERKLE_DIGEST_BYTES: u64 = 32;
    // With Rayon's default 2 MiB stacks, a worker occasionally overflows at
    // log_T = 26 on 16 threads. Nullstar's prover pools use the same 64 MiB.
    const WORKER_STACK_BYTES: usize = 64 << 20;

    pub(crate) struct Cli {
        pub(crate) list: bool,
        pub(crate) workload: Option<String>,
        pub(crate) elf: Option<PathBuf>,
        pub(crate) input: Option<PathBuf>,
        pub(crate) advice: Option<PathBuf>,
        pub(crate) expected: Option<PathBuf>,
        pub(crate) mem_json: Option<PathBuf>,
        perfetto: Option<PathBuf>,
        pub(crate) threads: usize,
        verify_threads: Option<usize>,
        admission: Option<DescriptorPolicy>,
        profile: bool,
        pub(crate) iterations: Option<u32>,
        pub(crate) pad_log_t: Option<u8>,
        pub(crate) config: Option<String>,
        pub(crate) mode: ProgramMode,
        pub(crate) decode: Option<DecodeMode>,
        pub(crate) pq_io: bool,
        pub(crate) eth_memory: bool,
    }

    fn parse_cli() -> DynResult<Cli> {
        let mut args = env::args().skip(1);
        let mut cli = Cli {
            list: false,
            workload: None,
            elf: None,
            input: None,
            advice: None,
            expected: None,
            mem_json: None,
            perfetto: None,
            threads: 1,
            verify_threads: None,
            admission: None,
            profile: true,
            iterations: None,
            pad_log_t: None,
            config: None,
            mode: ProgramMode::Committed,
            decode: None,
            pq_io: false,
            eth_memory: false,
        };
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--list" => cli.list = true,
                "--workload" => cli.workload = Some(next_arg(&mut args, "--workload")?),
                "--elf" => cli.elf = Some(PathBuf::from(next_arg(&mut args, "--elf")?)),
                "--input" => cli.input = Some(PathBuf::from(next_arg(&mut args, "--input")?)),
                "--advice" => cli.advice = Some(PathBuf::from(next_arg(&mut args, "--advice")?)),
                "--expected" => {
                    cli.expected = Some(PathBuf::from(next_arg(&mut args, "--expected")?));
                }
                "--perfetto" => cli.perfetto = Some(next_arg(&mut args, "--perfetto")?.into()),
                "--mem-json" => {
                    cli.mem_json = Some(PathBuf::from(next_arg(&mut args, "--mem-json")?));
                }
                "--threads" => cli.threads = next_arg(&mut args, "--threads")?.parse()?,
                "--verify-threads" => {
                    cli.verify_threads = Some(next_arg(&mut args, "--verify-threads")?.parse()?);
                }
                "--admission" => {
                    cli.admission = Some(match next_arg(&mut args, "--admission")?.as_str() {
                        "release" => DescriptorPolicy::release(),
                        "experimental" => DescriptorPolicy::experimental(),
                        other => return Err(format!("unknown --admission {other}").into()),
                    });
                }
                "--no-profile" => cli.profile = false,
                "--iterations" => {
                    cli.iterations = Some(next_arg(&mut args, "--iterations")?.parse()?);
                }
                "--pad-log-t" => {
                    cli.pad_log_t = Some(next_arg(&mut args, "--pad-log-t")?.parse()?);
                }
                "--config" => cli.config = Some(next_arg(&mut args, "--config")?),
                "--mode" => {
                    cli.mode = match next_arg(&mut args, "--mode")?.as_str() {
                        "committed" => ProgramMode::Committed,
                        "public" => ProgramMode::Public,
                        other => return Err(format!("unknown --mode {other}").into()),
                    };
                }
                "--decode" => {
                    cli.decode = Some(match next_arg(&mut args, "--decode")?.as_str() {
                        "strict" => DecodeMode::Strict,
                        "data-holes" => DecodeMode::DataHoles,
                        other => return Err(format!("unknown --decode {other}").into()),
                    });
                }
                "--pq-io" => cli.pq_io = true,
                "--eth-memory" => cli.eth_memory = true,
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        if cli.threads == 0 {
            return Err("--threads must be positive".into());
        }
        if cli.verify_threads == Some(0) {
            return Err("--verify-threads must be positive".into());
        }
        if !cli.profile && cli.perfetto.is_some() {
            return Err("--perfetto cannot be combined with --no-profile".into());
        }
        if cli.eth_memory {
            if cli.elf.is_none() || cli.advice.is_none() {
                return Err("--eth-memory requires --elf and --advice".into());
            }
            if cli.input.is_some()
                || cli.pq_io
                || cli.mem_json.is_some()
                || cli.mode != ProgramMode::Committed
            {
                return Err(
                    "--eth-memory uses committed mode, advice only and the jeth memory layout"
                        .into(),
                );
            }
        }
        Ok(cli)
    }

    fn next_arg(args: &mut impl Iterator<Item = String>, flag: &str) -> DynResult<String> {
        args.next()
            .ok_or_else(|| format!("missing value for {flag}").into())
    }

    pub(super) fn run() -> DynResult<()> {
        let cli = parse_cli()?;
        if cli.list {
            let list: Vec<Value> = BUILTINS
                .iter()
                .map(|&(name, suite, mapping, quick, full, cfg)| {
                    json!({
                        "name": name,
                        "suite": suite,
                        "mapping": mapping,
                        "default_quick_iters": quick,
                        "default_full_iters": full,
                        "configuration": cfg,
                    })
                })
                .collect();
            println!("{}", Value::Array(list));
            return Ok(());
        }

        ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .stack_size(WORKER_STACK_BYTES)
            .build_global()?;

        let spec = build_spec(&cli)?;
        measure_and_print(spec, &cli)
    }

    fn advice_ram_words(advice: &[u8], start_word: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        advice
            .chunks(8)
            .zip(start_word..)
            .filter_map(|(bytes, index)| {
                let mut lane = [0u8; 8];
                lane[..bytes.len()].copy_from_slice(bytes);
                let word = u64::from_le_bytes(lane);
                (word != 0).then_some((index, word))
            })
    }

    /// The benchmark row admits traces through log T 26, but the certificate covers
    /// it only for configurations without Xbigint. Under release admission the
    /// others register their certified fixture row, which admits traces through log T 22.
    fn single_row(
        configuration: Configuration,
        mode: ProgramMode,
        policy: DescriptorPolicy,
    ) -> DynResult<(RegistrationDescriptor, &'static str, Admission)> {
        let benchmark =
            rows::benchmark_for_configuration(configuration, mode, ContinuationScope::SingleOnly)?;
        match Admission::admit(policy, &benchmark.encode()) {
            Ok(admission) => Ok((benchmark, "benchmark", admission)),
            Err(AdmissionError::RouteUndefined) if policy == DescriptorPolicy::release() => {
                let fixture = rows::fixture(configuration, 1 << mode as u8)?;
                let admission = Admission::admit(policy, &fixture.encode())?;
                Ok((fixture, "fixture", admission))
            }
            Err(error) => Err(error.into()),
        }
    }

    fn measure_and_print(spec: WorkloadSpec, cli: &Cli) -> DynResult<()> {
        let preprocess_start = Instant::now();
        let scoped_block = spec.advice.is_some() && spec.configuration == RV64IM_ALL_XBIGINT;
        let policy = cli.admission.unwrap_or_else(|| {
            if scoped_block {
                DescriptorPolicy::release()
            } else {
                DescriptorPolicy::experimental()
            }
        });
        let (descriptor, row, admission) = if spec.advice.is_none() {
            single_row(spec.configuration, spec.mode, policy)?
        } else {
            let (descriptor, row) = if scoped_block {
                (
                    rows::scoped_eth_block(spec.configuration)?,
                    "scoped_eth_block",
                )
            } else {
                (
                    rows::continuation_advice_benchmark(spec.configuration)?,
                    "continuation_advice_benchmark",
                )
            };
            let admission = Admission::admit(policy, &descriptor.encode())?;
            (descriptor, row, admission)
        };
        let (preprocessing, mut memory_config, protected, entry_pc) = if spec.advice.is_some() {
            let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
                &spec.elf,
                spec.memory,
                spec.decode,
                (),
                false,
                spec.configuration,
                &admission,
            )?;
            let (image, memory_config, protected) = admitted.into_parts();
            (
                preprocessing,
                memory_config,
                Some(protected),
                image.entry_address,
            )
        } else {
            let Program {
                bytecode,
                image,
                entry_pc,
                memory_config,
            } = preprocess_with_configuration(
                &spec.elf,
                spec.memory,
                spec.decode,
                spec.configuration,
            )?;
            let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
                bytecode,
                image,
                MachineConfig {
                    program: spec.mode,
                    ..MachineConfig::default()
                },
                (),
                descriptor.digest(),
                &admission,
                entry_pc,
            )?;
            (preprocessing, memory_config, None, entry_pc)
        };
        let metadata = preprocessing.verifier().program().metadata();
        let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
        memory_config.program_size = Some(
            memory_config
                .program_size
                .unwrap_or(0)
                .max(8 * (image_end - ram_start)),
        );

        let preprocess_ms = preprocess_start.elapsed().as_secs_f64() * 1e3;
        let e2e_snap_before = sample_proc()?;

        let trace_before = sample_proc()?;
        let trace_start = Instant::now();
        let mut output = if let Some(advice) = &spec.advice {
            let bytecode = preprocessing.bytecode();
            let image = preprocessing.image();
            let memory = MemoryLayout::try_new(&memory_config)?;
            let mut backend = SourceTracerBackend::for_bytecode(bytecode, spec.decode)
                .with_program_end_limit(memory.stack_end);
            if let Some(protected) = protected {
                backend = backend.with_protected_words(protected);
            }
            let fixture = PortFixture::new(bytecode.configuration().source_profile())
                .ok_or("missing Keccak port fixture")?;
            let program = JoltProgram::from_elf_bytes_with_profile(
                spec.elf.clone(),
                fixture.profile().base_isa(),
            );
            let inputs = TraceInputs::new(
                spec.input.clone(),
                advice.clone(),
                Vec::new(),
                memory_config,
            );
            let traced = Execution::trace_ports_with_straddles(
                &backend, &program, inputs, fixture, bytecode, &image, entry_pc,
            )?;
            let (mut execution, ports, straddles) = traced.trace;
            execution.ports = ports;
            execution.straddles = straddles;
            TraceOutput::with_dimensions(
                traced.dimensions,
                execution,
                traced.device,
                traced.final_memory,
                traced.advice_tape,
            )
        } else {
            trace_adapt(
                &spec.elf,
                &spec.input,
                &memory_config,
                spec.decode,
                preprocessing.bytecode(),
                &preprocessing.image(),
                entry_pc,
            )?
        };
        let trace_phase = Metrics::elapsed(trace_start, trace_before)?;
        let trace_ms = trace_phase.wall_ms;

        if output.device.panic {
            return Err(format!("guest {} panicked during execution", spec.name).into());
        }
        if let Some(expected) = &spec.expected {
            if output.device.outputs != *expected {
                return Err(format!(
                    "guest {} output mismatch: got {:02x?}, expected {:02x?}",
                    spec.name, output.device.outputs, expected
                )
                .into());
            }
        }
        if spec.advice.is_some() {
            // Untrusted advice is committed via WHIR rather than carried in the public statement.
            output.device.untrusted_advice.clear();
        }

        let cycles = output.dimensions.trace_length;
        let mut trace = output.trace;
        let keccak_calls = trace.ports.len();
        let statement = Statement {
            continuation: None,
            device: output.device,
        };

        let witness_before = sample_proc()?;
        let witness_start = Instant::now();
        let natural_log_t = trace.log_T();
        let log_T = cli
            .pad_log_t
            .map_or(natural_log_t, |p| p.max(natural_log_t));
        let trace_sizes = descriptor.fields().sizes.trace_bits;
        if trace_sizes.checked_shr(u32::from(log_T)).unwrap_or(0) & 1 == 0 {
            let largest = 63 - trace_sizes.leading_zeros().min(63);
            return Err(format!(
                "log T {log_T} is outside the {row} row, which admits traces through log T {largest}"
            )
            .into());
        }
        let log_K_ram = trace
            .log_K_ram
            .max((image_end - 1).bit_width() as u8)
            .max(spec.configuration.min_log_ram() as u8);
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::try_from(u64::from(log_T))?,
            log_K_ram,
            trace.final_pc(),
        )?;
        if log_T > natural_log_t {
            let stall = CycleFacts::stall(preprocessing.bytecode(), trace.final_pc())
                .ok_or("cannot pad a trace without a terminal stall")?;
            trace.facts.resize(1 << log_T, stall);
        }
        let mut initial_ram = preprocessing.initial_ram(&checked);
        if let Some(advice) = &spec.advice {
            let region = AdviceRegion::new(&statement.device.memory_layout, advice.len() as u64)?;
            initial_ram.extend(advice_ram_words(advice, region.start_word()));
            initial_ram.sort_unstable_by_key(|&(index, _)| index);
        }
        let witness = BinaryJoltWitness::from_captured_facts(
            checked.layout().clone(),
            preprocessing.shared_bytecode().clone(),
            &trace.facts,
            initial_ram,
            &statement.device.memory_layout,
            &trace.ports,
            &trace.straddles,
            trace.precompile_records.take(),
            Some(&trace.gf_pairs),
        )?;
        drop(trace);
        let witness_phase = Metrics::elapsed(witness_start, witness_before)?;
        let witness_ms = witness_phase.wall_ms;

        let intrinsic = compute_intrinsic_live_state(&checked, &witness, &preprocessing)?;
        let log_K_bytecode = checked.layout().log_K_bytecode();
        let padded_cycles = witness.cycle_count();

        let profiler = cli.profile.then(SpanProfiler::install).transpose()?;
        let prove_before = sample_proc()?;
        let prove_start = Instant::now();
        let bytes = if let Some(advice) = &spec.advice {
            let proof = prove_with_untrusted_advice_in(
                &preprocessing,
                &statement,
                &witness,
                &BinaryJoltBackend::optimized(),
                &CpuBackend,
                advice,
                SourcePreparation::Cpu,
            )?;
            tracing::info_span!("rv64i.witness_drop").in_scope(|| drop(witness));
            proof
        } else {
            prove_owned(
                &preprocessing,
                &statement,
                witness,
                &BinaryJoltBackend::optimized(),
                &CpuBackend,
                |_| {},
            )?
        };
        let elapsed = prove_start.elapsed();
        let prove_after = sample_proc()?;
        let profile = profiler.map(|profiler| profiler.finish(elapsed));
        let prove_ms = elapsed.as_secs_f64() * 1e3;

        let verify_pool = ThreadPoolBuilder::new()
            .num_threads(cli.verify_threads.unwrap_or(cli.threads))
            .stack_size(WORKER_STACK_BYTES)
            .build()?;
        let verify_phase = verify_pool.install(|| -> DynResult<Metrics> {
            let verify_before = sample_proc()?;
            let verify_start = Instant::now();
            if let Some(advice) = &spec.advice {
                let verified_advice_bytes = verify(VerifyRequest::required_bytes(
                    preprocessing.verifier(),
                    &statement,
                    &bytes,
                ))?;
                if verified_advice_bytes != advice.len() as u64 {
                    return Err(format!(
                        "verified advice length {verified_advice_bytes} differs from {}",
                        advice.len()
                    )
                    .into());
                }
            } else {
                verify(VerifyRequest::bytes(
                    preprocessing.verifier(),
                    &statement,
                    &bytes,
                    ByteAdmission::Execution,
                    Single::default(),
                ))?;
            }
            Ok(Metrics::elapsed(verify_start, verify_before)?)
        })?;
        let verify_ms = verify_phase.wall_ms;
        let verify_ri = verify_phase.ri_instructions;

        let end_snap = sample_proc()?;
        let e2e_ms = trace_ms + witness_ms + prove_ms;
        let prove_s = prove_ms / 1e3;
        let e2e_s = e2e_ms / 1e3;
        let peak_rss_kib = end_snap.peak_rss_bytes / KIB;
        let peak_phys_kib = end_snap.lifetime_max_phys_bytes.map(|b| b / KIB);
        let peak_intrinsic_kib = intrinsic
            .get("peak_intrinsic_kib")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let rss_to_intrinsic = if peak_intrinsic_kib > 0 {
            Some((peak_rss_kib as f64) / (peak_intrinsic_kib as f64))
        } else {
            None
        };

        let phase = |name: &str, metrics: Metrics| {
            let mut value = json!(metrics);
            value["phase"] = json!(name);
            value
        };
        let mut phases = vec![phase("trace", trace_phase), phase("witness", witness_phase)];
        if let Some(profile) = &profile {
            for stage in &profile.top_level_spans {
                let span = &profile.spans[stage.id];
                let mut record = phase(stage.name, stage.metrics);
                record["fields"] = json!(span.fields);
                phases.push(record);
            }
        }
        phases.push(phase("verify", verify_phase));
        let mut summary = json!({
            "workload": spec.name,
            "mapping": spec.mapping,
            "configuration": spec.configuration.to_string(),
            "mode": format!("{:?}", spec.mode),
            "threads": rayon::current_num_threads(),
            "verify_threads": verify_pool.current_num_threads(),
            "verified": true,
            "outputs": hex::encode(&statement.device.outputs),
            "admission": if policy == DescriptorPolicy::release() { "release" } else { "experimental" },
            "descriptor_row": row,
            "profiled": profile.is_some(),
            "preprocess_ms": preprocess_ms,
            "cycles": cycles,
            "padded_cycles": padded_cycles,
            "log_T": log_T,
            "log_K_ram": log_K_ram,
            "log_K_bytecode": log_K_bytecode,
            "keccak_calls": keccak_calls,
            "input_bytes": spec.input.len(),
            "advice_bytes": spec.advice.as_ref().map_or(0, Vec::len),
            "proof_bytes": bytes.len(),
            "trace_ms": trace_ms,
            "witness_ms": witness_ms,
            "e2e_ms": e2e_ms,
            "verify_ms": verify_ms,
            "cyc_per_s": (cycles as f64) / prove_s.max(1e-9),
            "padded_cyc_per_s": (padded_cycles as f64) / prove_s.max(1e-9),
            "e2e_cyc_per_s": (cycles as f64) / e2e_s.max(1e-9),
            "peak_rss_kib": peak_rss_kib,
            "peak_phys_footprint_kib": peak_phys_kib,
            "end_phys_footprint_kib": end_snap.phys_footprint_bytes.map(|b| b / KIB),
            "end_resident_kib": end_snap.resident_bytes.map(|b| b / KIB),
            "ri_instructions": diff_opt(prove_after.ri_instructions, e2e_snap_before.ri_instructions),
            "prove_ri_instructions": diff_opt(prove_after.ri_instructions, prove_before.ri_instructions),
            "verify_ri_instructions": verify_ri,
            "ri_cycles": diff_opt(prove_after.ri_cycles, e2e_snap_before.ri_cycles),
            "prove_ri_cycles": diff_opt(prove_after.ri_cycles, prove_before.ri_cycles),
            "rss_to_intrinsic_ratio": rss_to_intrinsic,
            "intrinsic_live_state": intrinsic,
            "phases": phases,
        });
        if let Some(profile) = &profile {
            if let Some(path) = &cli.perfetto {
                profile.write_perfetto_json(path)?;
                summary["perfetto_trace"] = json!(path);
            }
            profile.add_to(&mut summary)?;
        } else {
            summary["prove_ms"] = json!(prove_ms);
        }
        println!("{summary}");
        Ok(())
    }

    fn compute_intrinsic_live_state(
        checked: &CheckedInputs<'_, WhirBits>,
        witness: &BinaryJoltWitness,
        preprocessing: &ProverPreprocessing<WhirBits>,
    ) -> DynResult<Value> {
        let placement = checked.families().placement();
        let committed_sheets = placement.committed_sheets();
        let log_rows = placement.log_rows();
        let trace_sheets = 1_u64 << checked.layout().log_sheets();
        let witness_bits_bytes = u64::try_from(witness.bits().len())?
            .saturating_mul(u64::try_from(size_of::<BitsRow>())?);
        let initial_ram_bytes = u64::try_from(witness.initial_ram().len())?.saturating_mul(16);
        let final_ram_bytes = u64::try_from(witness.final_ram().len())?.saturating_mul(8);

        let set = preprocessing.registered_parameters()?;
        let geometry = BitsGeometry { log_rows };
        let context = TraceContext::for_opening(geometry, set, checked.trace_opening())?;
        let schedule = context.into_schedule();
        let (whir_d, whir_k, leaf_bytes, whir_codeword_bytes, merkle_tree_bytes) =
            if let Some(level0) = schedule.levels().first() {
                let leaves = 1_u64.checked_shl(u32::try_from(level0.d)?).unwrap_or(0);
                let leaf_b = u64::try_from(level0.leaf_bytes)?;
                let codeword = leaves.saturating_mul(leaf_b);
                let merkle = leaves.saturating_mul(2).saturating_mul(MERKLE_DIGEST_BYTES);
                (level0.d, level0.k, leaf_b, codeword, merkle)
            } else {
                (0, 0, 0, 0, 0)
            };

        let cycles = u64::try_from(witness.cycle_count())?;
        let sumcheck_poly_unit_bytes = cycles.saturating_mul(F128_BYTES);
        let commit_phase_bytes = witness_bits_bytes
            .saturating_add(whir_codeword_bytes)
            .saturating_add(merkle_tree_bytes);
        let sumcheck_phase_bytes = witness_bits_bytes
            .saturating_add(merkle_tree_bytes)
            .saturating_add(sumcheck_poly_unit_bytes.saturating_mul(4));
        let peak_intrinsic_bytes = commit_phase_bytes.max(sumcheck_phase_bytes);

        Ok(json!({
            "committed_sheets": committed_sheets,
            "trace_sheets": trace_sheets,
            "log_rows": log_rows,
            "whir_parameter_set": set.id(),
            "whir_parameter_name": set.name(),
            "whir_level0_d": whir_d,
            "whir_level0_k": whir_k,
            "whir_level0_leaf_bytes": leaf_bytes,
            "witness_bits_kib": witness_bits_bytes / KIB,
            "initial_ram_kib": initial_ram_bytes / KIB,
            "final_ram_kib": final_ram_bytes / KIB,
            "whir_codeword_kib": whir_codeword_bytes / KIB,
            "merkle_tree_kib": merkle_tree_bytes / KIB,
            "sumcheck_poly_unit_kib": sumcheck_poly_unit_bytes / KIB,
            "commit_phase_intrinsic_kib": commit_phase_bytes / KIB,
            "sumcheck_phase_intrinsic_kib": sumcheck_phase_bytes / KIB,
            "peak_intrinsic_kib": peak_intrinsic_bytes / KIB,
        }))
    }
}
