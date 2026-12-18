//! Prove a jeth block via the shared resident continuation stream/join path
//! (`--flat`) or verify its recursion root (`ELF ...` / `--export`).

#![expect(
    clippy::print_stdout,
    reason = "the benchmark runner emits structured JSON timing and marker records"
)]

#[path = "prove_block/cuts.rs"]
mod cuts;
#[path = "prove_block/events.rs"]
mod events;
#[path = "prove_block/options.rs"]
mod options;
#[cfg(any(feature = "cuda", test))]
#[path = "prove_block/pool.rs"]
mod pool;
#[path = "shared/run_scope.rs"]
mod run_scope;

#[cfg(all(unix, any(feature = "cuda", test)))]
use libc::{
    c_uint, openat, EBADF, O_CLOEXEC, O_CREAT, O_DIRECTORY, O_EXCL, O_NOFOLLOW, O_NONBLOCK,
    O_WRONLY,
};
#[cfg(all(unix, any(feature = "cuda", test)))]
use std::ffi::CString;
#[cfg(any(feature = "cuda", test))]
use std::ffi::OsStr;
#[cfg(any(feature = "cuda", test))]
use std::fs::{Metadata, OpenOptions};
#[cfg(all(unix, any(feature = "cuda", test)))]
use std::io::Error as IoError;
#[cfg(any(feature = "cuda", test))]
use std::io::ErrorKind;
#[cfg(all(unix, feature = "cuda"))]
use std::io::{stderr, stdout};
#[cfg(all(unix, any(feature = "cuda", test)))]
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd};
#[cfg(all(unix, any(feature = "cuda", test)))]
use std::os::unix::{
    ffi::OsStrExt,
    fs::{MetadataExt, OpenOptionsExt},
};
#[cfg(feature = "cuda")]
use std::panic::{catch_unwind, AssertUnwindSafe};
#[cfg(any(feature = "cuda", test))]
use std::path::Component;
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "cuda")]
use std::time::Duration;
use std::{
    collections::VecDeque,
    env,
    ffi::OsString,
    fs::{self, File},
    io::{BufWriter, Read, Result as IoResult, Write},
    path::{Path, PathBuf},
    thread::{self, Builder, ScopedJoinHandle},
    time::Instant,
};

use binary_jolt_arith::{Addon, Configuration, LOG_T_MAX};
#[cfg(feature = "cuda")]
use binary_jolt_cuda::{
    continuation_plan::{AdvisedCut, AdvisedWhirPlan, StrictReleaseStreamPlan},
    prefer_eager_module_loading, virtual_operand_capability, CudaBackend, WarmPool,
    RELEASE_CONFIGURATION,
};
#[cfg(feature = "cuda")]
use binary_jolt_prover::profiling::{sample_proc, KIB};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use binary_jolt_prover::prover::dispose_panic_payload;
use binary_jolt_prover::{
    profiling::{Profile, SpanProfiler},
    prover::{CpuBackend, ProvingBackend},
};
#[cfg(feature = "cuda")]
use binary_jolt_recursion::{
    arm_warm_teardown_watchdog, swallow_cleanup_panic, GpuNodeProver, ScoutedBlock, WarmBlockInput,
    WarmProgramRunner, WARM_FAULT_TEARDOWN_TIMEOUT_MS, WARM_TEARDOWN_TIMEOUT_MS,
};
use binary_jolt_recursion::{
    ethblock_memory::{expected_output_bytes, RESULT_BYTES},
    guest::{CensusGuestBuilder, GuestImage},
    pin_host_allocator, prove_program_with_backends, BlockChunkTiming, BlockChunkWire,
    ChunkBackend, ChunkSource, CpuNodeProver, CutRefusal, NodeGuest, NodeProver, PipelineResult,
    ProgramRequest, ProofEvent, ScoutRetentionOutcome, ETHEREUM_BLOCK_MEMORY,
};
#[cfg(any(feature = "cuda", test))]
use binary_jolt_recursion::{ScoutRetention, DEFAULT_SCOUT_RETENTION_MAX_BYTES};
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use binary_jolt_tracer::transpile::{NativeSegmentOptions, NativeSegmentProgram};
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{self, RV64IM_ALL_XBIGINT, RV64IM_ZICCLSM_XKECCAK},
        Admission, DescriptorPolicy,
    },
    format::FORMAT_EPOCH,
    HashSuite,
};
#[cfg(feature = "cuda")]
use binary_jolt_verifier::{advice::AdviceRegion, statement::TraceExponent};
use clap::Parser;
use cuts::{Inputs, Manifest};
use events::Events;
use options::{Args, Row};
use run_scope::policy_name;
use serde_json::{json, Value};
use tracing::{
    dispatcher::{self, DefaultGuard},
    info_span,
};

fn main() -> PipelineResult<()> {
    // SAFETY: first statement of `main` in a standalone binary with no
    // library-constructor threads, before spawning any thread or calling CUDA.
    let _ = unsafe { pin_host_allocator() };
    #[cfg(feature = "cuda")]
    {
        // SAFETY: before any thread or CUDA call; `pin_host_allocator` is single-threaded.
        let _ = unsafe { prefer_eager_module_loading() };
    }
    let started = Instant::now();
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--flat") && has_warm_blocks_flag(&args) {
        #[cfg(feature = "cuda")]
        {
            run_flat_warm_cli(args)?;
            return Ok(());
        }
        #[cfg(not(feature = "cuda"))]
        {
            return Err(
                "prove_block --flat --warm-blocks requires building with --features cuda".into(),
            );
        }
    }
    if try_run_flat(&args, started)? {
        return Ok(());
    }
    let args = Args::parse();
    if args.cuda {
        #[cfg(feature = "cuda")]
        {
            return run_recursive(
                ChunkBackend::Cuda {
                    ordinal: 0,
                    retain_scout: args.retain_scout,
                },
                args,
                GpuNodeProver::default(),
            );
        }
        #[cfg(not(feature = "cuda"))]
        return Err("prove_block --cuda requires building with --features cuda".into());
    }
    run_recursive(ChunkBackend::Cpu, args, CpuNodeProver)
}

fn build_recursive_guest(
    guests: &CensusGuestBuilder,
    cap: u32,
    args: &Args,
    events: &Events,
    run: &mut Value,
) -> PipelineResult<GuestImage> {
    // Leave process slots for the build runner and trap inventory.
    let image = guests.build_capped(cap)?;
    #[cfg(feature = "cuda")]
    if args.cuda {
        pool::configure_cuda_pool()?;
    }
    if args.events.is_some() {
        run["threads"] = json!(rayon::current_num_threads());
        events.write(run)?;
    }
    Ok(image)
}

fn run_recursive(
    chunk_backend: ChunkBackend,
    args: Args,
    prover: impl NodeProver,
) -> PipelineResult<()> {
    let (files, [target, build_runner, llvm_objdump, output]) = args
        .paths
        .split_last_chunk::<4>()
        .ok_or("missing target, build runner, llvm-objdump or output directory")?;
    fs::create_dir_all(output)?;
    let events = Events::new(args.events.as_ref().map(File::create).transpose()?);
    let scope = args.scope()?;
    let (policy, profile) = args.supported_policy(scope.base.selected_row(), scope.log_t)?;
    let advice;
    let mut inputs = None;
    let mut replay = None;
    let chunks = match (args.export.as_deref(), files) {
        (Some(directory), []) => ChunkSource::Export(directory),
        (None, [elf, input, expected]) => {
            let program = fs::read(elf)?;
            let input = fs::read(input)?;
            let expected_output = fs::read(expected)?;
            if args.export_cuts.is_some() || args.replay_cuts.is_some() {
                let digests = Inputs::new(&program, &input, &expected_output);
                if let Some(directory) = &args.replay_cuts {
                    replay = Some(Manifest::read(
                        directory,
                        &digests,
                        scope.chunk_cap,
                        &events,
                    )?);
                }
                inputs = Some(digests);
            }
            advice = postcard::to_stdvec(&input)?;
            drop(input);
            let expected_output = expected_output_bytes(
                &expected_output,
                usize::try_from(ETHEREUM_BLOCK_MEMORY.max_output_size)? - RESULT_BYTES,
            )?;
            let request = ProgramRequest {
                program,
                advice: &advice,
                expected_output,
                memory: ETHEREUM_BLOCK_MEMORY,
                configuration: scope.configuration,
                public_input: Vec::new(),
                chunk_cap: scope.chunk_cap,
                log_T: scope.log_t,
                ram: Default::default(),
                replay_cuts: replay
                    .as_ref()
                    .map(|plan| (&plan.memory_layout, plan.chunks.as_slice())),
            };
            match &profile {
                Some(profile) => ChunkSource::Profiled(request, profile),
                None => ChunkSource::Stream(request),
            }
        }
        _ => return Err("provide ELF INPUT EXPECTED or --export DIR".into()),
    };
    let directory = args.export_cuts.as_ref().unwrap_or(output);
    fs::create_dir_all(directory)?;
    if let Some(source) = &args.replay_cuts {
        if source.canonicalize()? == directory.canonicalize()? {
            return Err("replay output must be separate from the control export".into());
        }
    }
    let guests = CensusGuestBuilder {
        target: target.clone(),
        build_runner: build_runner.clone(),
        llvm_objdump: llvm_objdump.clone(),
    };
    let chunk_route = if args.export.is_some() {
        "export"
    } else {
        chunk_backend.route()
    };
    let node_route = prover.route();
    let retained_scout = args.retain_scout && args.export.is_none();
    let mut run = json!({
        "kind": "run",
        "cuda_chunks": args.cuda && args.export.is_none(),
        "cuda_nodes": args.cuda,
        "retained_scout": retained_scout,
        "chunk_route": chunk_route,
        "node_route": node_route,
        "experimental": args.row == Row::Benchmark,
        "chunk_admission": policy_name(*scope.base.policy()), "node_admission": "release",
        "log_t": scope.log_t, "chunk_cap": scope.chunk_cap,
        "base_digest": hex::encode(scope.base.selected_row().digest().0),
        "node_digest": hex::encode(scope.node.digest().0),
        "source": if args.export.is_some() { "export" } else if replay.is_some() { "replay" } else { "stream" },
        "capacity_policy": policy,
        "run_profile": profile.as_ref().map(|p| p.run.capacities().iter().map(|(ty, n)| [u32::from(ty.id()), n]).collect::<Vec<_>>()),
        "block": inputs.as_ref().map(|digests| &digests.input),
    });
    let profiler = SpanProfiler::install()?;
    let started = Instant::now();
    let mut nodes = 0usize;
    let mut observed = Vec::new();
    let result = prove_program_with_backends(
        chunks,
        chunk_backend,
        &scope.base,
        &scope.node,
        NodeGuest::Build(&mut || {
            build_recursive_guest(&guests, scope.chunk_cap, &args, &events, &mut run)
        }),
        prover,
        |event| {
            match event {
                ProofEvent::Chunk {
                    index,
                    route,
                    proof,
                    context,
                    request,
                    cut,
                    records,
                    memory_layout,
                    native_key,
                    prove_seconds,
                    verify_seconds,
                    ..
                } => {
                    events.write(&json!({
                        "kind": "chunk", "index": index, "route": route,
                        "proof_bytes": proof.len(),
                        "request_bytes": request.len(), "context_bytes": context.len(),
                        "cut": cut, "native_key": hex::encode(native_key),
                        "capacities": records.iter().map(|e| [u32::from(e.ty().id()), e.capacity()]).collect::<Vec<_>>(),
                        "prove_seconds": prove_seconds, "verify_seconds": verify_seconds,
                    }))?;
                    if let (Some(control), Some(plan)) = (&args.replay_cuts, &replay) {
                        plan.check_request(policy, control, index, context, request)?;
                    }
                    fs::write(output.join(format!("chunk-{index}.bin")), proof)?;
                    cuts::write_request(directory, index, context, request)?;
                    if inputs.is_some() {
                        observed.push(*cut);
                    }
                    if !cut.role.has_output() {
                        if let Some(inputs) = inputs.take() {
                            let manifest = Manifest {
                                inputs,
                                format_epoch: FORMAT_EPOCH,
                                capacity_policy: policy,
                                memory_layout: memory_layout.clone(),
                                chunks: std::mem::take(&mut observed),
                            };
                            manifest.write(directory, scope.chunk_cap)?;
                        }
                        cuts::write_index(directory, index + 1)?;
                    }
                }
                ProofEvent::BaseStreamReleased => events.write(&json!({
                    "kind": "base_stream_released",
                }))?,
                ProofEvent::NodeAttempt(attempt) => events.node(attempt)?,
                ProofEvent::RootVerified { verify_seconds } => events.write(&json!({
                    "kind": "root", "verify_seconds": verify_seconds,
                }))?,
                ProofEvent::Node {
                    interval: (start, end),
                    frame,
                    expanded_rows,
                } => {
                    nodes += 1;
                    let name = format!("node-{start}-{end}");
                    fs::write(output.join(format!("{name}.frame")), frame)?;
                    println!(
                        "{}",
                        json!({
                            "kind": "node", "name": name, "expanded_rows": expanded_rows,
                            "elapsed_seconds": started.elapsed().as_secs_f64(),
                        })
                    );
                }
            }
            Ok(())
        },
    );
    if let Err(error) = &result {
        if let (Some(plan), Some(refusal)) = (&replay, error.downcast_ref::<CutRefusal>()) {
            cuts::log_refusal(&events, &plan.inputs.input, refusal)?;
        }
    }
    let root = result?;
    let elapsed = started.elapsed();
    let profile = profiler.finish(elapsed);
    events.summary(root.chunks.len())?;
    fs::write(output.join("root.frame"), &root.root.frame)?;
    let mut summary = json!({
        "kind": "block", "root_verified": true, "nodes": nodes,
        "retained_scout": retained_scout,
        "chunk_route": chunk_route, "node_route": node_route,
        "threads": rayon::current_num_threads(),
        "experimental": args.row == Row::Benchmark,
        "chunk_admission": policy_name(*scope.base.policy()), "node_admission": "release",
        "log_t": scope.log_t, "chunk_cap": scope.chunk_cap,
        "base_digest": hex::encode(scope.base.selected_row().digest().0),
        "node_digest": hex::encode(scope.node.digest().0),
        "chunks": root.interval.receipt().end,
        "interval": [root.interval.receipt().start, root.interval.receipt().end],
        "elapsed_seconds": elapsed.as_secs_f64(),
    });
    if let Some(path) = &args.perfetto {
        profile.write_perfetto_json(path)?;
        summary["perfetto_trace"] = json!(path);
    }
    profile.add_to(&mut summary)?;
    events.write(&summary)?;
    println!("{summary}");
    Ok(())
}

#[derive(Parser)]
#[command(
    bin_name = "prove_block --flat",
    about = "Prove and verify a flat continuation stream"
)]
struct FlatArgs {
    #[arg(long)]
    release: bool,
    /// Stream strict release cuts as they arrive (mask 63, log T 26).
    #[arg(long)]
    cuda: bool,
    /// Size the whole block and retain bounded replay data and RAM through CUDA setup.
    #[arg(long, requires = "cuda", overrides_with = "no_retain_scout")]
    retain_scout: bool,
    /// Size the whole block, discard the plans and execute again for proving.
    #[arg(long, requires = "cuda", overrides_with = "retain_scout")]
    no_retain_scout: bool,
    /// Select whole-block retention with this byte limit (default 8 GiB).
    /// Exceeding the limit falls back to two passes.
    #[arg(long, requires = "cuda", conflicts_with = "no_retain_scout")]
    retain_scout_max_bytes: Option<u64>,
    #[arg(long)]
    verify_parity: bool,
    #[arg(long, default_value = "sha3_256", value_parser = parse_suite)]
    suite: HashSuite,
    #[arg(long, default_value_t = 26, value_parser = clap::value_parser!(u8).range(1..=i64::from(LOG_T_MAX)))]
    log_t: u8,
    #[arg(long, default_value_t = size_of::<u64>())]
    phase_bytes: usize,
    #[arg(long)]
    configuration_mask: Option<u16>,
    #[arg(long)]
    markers_out: Option<PathBuf>,
    #[arg(long, value_name = "PATH")]
    perfetto: Option<PathBuf>,
    elf: PathBuf,
    input: PathBuf,
    expected: PathBuf,
    output: Option<PathBuf>,
}

#[cfg(feature = "cuda")]
#[derive(Parser)]
#[command(
    bin_name = "prove_block --flat",
    about = "Prove sequential flat continuation blocks in a warm program-only CUDA runner"
)]
struct WarmFlatArgs {
    #[arg(long)]
    release: bool,
    #[arg(long)]
    cuda: bool,
    #[arg(long, requires = "cuda", overrides_with = "no_retain_scout")]
    retain_scout: bool,
    #[arg(long, requires = "cuda", overrides_with = "retain_scout")]
    no_retain_scout: bool,
    #[arg(long, requires = "cuda", conflicts_with = "no_retain_scout")]
    retain_scout_max_bytes: Option<u64>,
    #[arg(long)]
    verify_parity: bool,
    #[arg(long, default_value = "sha3_256", value_parser = parse_suite)]
    suite: HashSuite,
    #[arg(long, default_value_t = 26, value_parser = clap::value_parser!(u8).range(1..=i64::from(LOG_T_MAX)))]
    log_t: u8,
    #[arg(long, default_value_t = size_of::<u64>())]
    phase_bytes: usize,
    #[arg(long)]
    configuration_mask: Option<u16>,
    #[arg(long)]
    markers_out: Option<PathBuf>,
    #[arg(long, value_name = "PATH")]
    perfetto: Option<PathBuf>,
    /// Run sequential block requests in one persistent program-only CUDA runner.
    /// Format: `INPUT,EXPECTED[,OUTPUT]` per request; repeat the flag or separate
    /// requests with `;`.
    #[arg(long = "warm-blocks", value_name = "SPEC", required = true)]
    warm_blocks: Vec<String>,
    elf: PathBuf,
}

fn has_warm_blocks_flag(argv: &[OsString]) -> bool {
    for arg in argv.iter().skip(1) {
        if arg == "--" {
            break;
        }
        if arg == "--warm-blocks"
            || arg
                .to_str()
                .is_some_and(|text| text.starts_with("--warm-blocks="))
        {
            return true;
        }
    }
    false
}

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct WarmBlockSpec {
    input: PathBuf,
    expected: PathBuf,
    output: Option<PathBuf>,
}

#[cfg(any(feature = "cuda", test))]
fn parse_warm_blocks(raw: &[String]) -> PipelineResult<Vec<WarmBlockSpec>> {
    let mut specs = Vec::new();
    for group in raw {
        for item in group.split(';') {
            let item = item.trim();
            if item.is_empty() {
                continue;
            }
            let mut parts = item.split(',');
            let input = parts
                .next()
                .filter(|s| !s.is_empty())
                .ok_or("expected --warm-blocks INPUT,EXPECTED[,OUTPUT]")?;
            let expected = parts
                .next()
                .filter(|s| !s.is_empty())
                .ok_or("expected --warm-blocks INPUT,EXPECTED[,OUTPUT]")?;
            let output = parts.next().filter(|s| !s.is_empty()).map(PathBuf::from);
            if parts.next().is_some() {
                return Err("too many fields in --warm-blocks INPUT,EXPECTED[,OUTPUT]".into());
            }
            specs.push(WarmBlockSpec {
                input: PathBuf::from(input),
                expected: PathBuf::from(expected),
                output,
            });
        }
    }
    if specs.is_empty() {
        return Err("--warm-blocks requires at least one INPUT,EXPECTED[,OUTPUT] entry".into());
    }
    Ok(specs)
}

#[cfg(any(feature = "cuda", test))]
fn request_artifact_path(base: &Path, index: usize, total: usize) -> PathBuf {
    if total <= 1 {
        return base.to_path_buf();
    }
    let name = base
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("request");
    let indexed = match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => format!("{stem}-req-{index}.{ext}"),
        _ => format!("{name}-req-{index}"),
    };
    base.with_file_name(indexed)
}

#[cfg(any(feature = "cuda", test))]
fn paths_overlap(a: &Path, b: &Path) -> bool {
    a == b || a.starts_with(b) || b.starts_with(a)
}

#[cfg(all(unix, any(feature = "cuda", test)))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct FileIdentity(u64, u64);
#[cfg(all(not(unix), any(feature = "cuda", test)))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct FileIdentity(PathBuf);

#[cfg(any(feature = "cuda", test))]
struct ResolvedPath {
    full: PathBuf,
    exists: bool,
    ancestors: Vec<FileIdentity>,
    missing_suffix: Vec<OsString>,
}

#[cfg(any(feature = "cuda", test))]
impl ResolvedPath {
    fn identity(&self) -> Option<&FileIdentity> {
        self.exists.then(|| self.ancestors.last()).flatten()
    }

    fn parent_identity(&self) -> Option<&FileIdentity> {
        if self.exists {
            self.ancestors
                .len()
                .checked_sub(2)
                .and_then(|index| self.ancestors.get(index))
        } else if self.missing_suffix.len() == 1 {
            self.ancestors.last()
        } else {
            None
        }
    }
}

#[cfg(any(feature = "cuda", test))]
fn suffix_overlaps(a: &[OsString], b: &[OsString]) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

#[cfg(any(feature = "cuda", test))]
fn resolved_overlaps(a: &ResolvedPath, b: &ResolvedPath) -> bool {
    if paths_overlap(&a.full, &b.full) {
        return true;
    }
    if let (Some(a_near), Some(b_near)) = (a.ancestors.last(), b.ancestors.last()) {
        if a_near == b_near && suffix_overlaps(&a.missing_suffix, &b.missing_suffix) {
            return true;
        }
        if a.exists && b.ancestors.contains(a_near) {
            return true;
        }
        if b.exists && a.ancestors.contains(b_near) {
            return true;
        }
    }
    false
}

#[cfg(any(feature = "cuda", test))]
struct ValidatedWarmPlan {
    elf: File,
    request_reads: Vec<(File, File)>,
    read_paths: Vec<ResolvedPath>,
    read_identities: Vec<FileIdentity>,
    read_labels: Vec<String>,
    read_parent_leaves: Vec<(FileIdentity, OsString)>,
    outputs: Vec<Option<ResolvedPath>>,
    markers: Vec<Option<ResolvedPath>>,
    perfettos: Vec<Option<ResolvedPath>>,
}

#[cfg(any(feature = "cuda", test))]
#[derive(Default)]
struct StdStreamIdentities {
    stdout: Option<FileIdentity>,
    stderr: Option<FileIdentity>,
}

#[cfg(any(feature = "cuda", test))]
struct PinnedOutputPlan {
    pinned: PinnedOutputDir,
    dir_id: FileIdentity,
    ancestors: Vec<FileIdentity>,
}

#[cfg(any(feature = "cuda", test))]
struct PinnedTraceParent {
    pinned: PinnedOutputDir,
    canonical_parent: PathBuf,
    leaf: OsString,
}

#[cfg(any(feature = "cuda", test))]
struct PinnedOutputDir {
    #[cfg(unix)]
    dir: File,
    #[cfg(not(unix))]
    path: PathBuf,
}

#[cfg(any(feature = "cuda", test))]
struct ReservedWarmRequest {
    input: File,
    expected: File,
    output: Option<PinnedOutputDir>,
    markers: Option<File>,
    perfetto: Option<(PathBuf, File)>,
}

#[cfg(any(feature = "cuda", test))]
struct ReservedWarmPlan {
    elf: File,
    requests: Vec<ReservedWarmRequest>,
}

#[cfg(all(unix, any(feature = "cuda", test)))]
fn file_identity_from_metadata(meta: &Metadata, _canonical: &Path) -> FileIdentity {
    FileIdentity(meta.dev(), meta.ino())
}

#[cfg(all(not(unix), any(feature = "cuda", test)))]
fn file_identity_from_metadata(_meta: &Metadata, canonical: &Path) -> FileIdentity {
    FileIdentity(canonical.to_path_buf())
}

#[cfg(any(feature = "cuda", test))]
fn file_identity(canonical: &Path) -> PipelineResult<FileIdentity> {
    let meta = fs::metadata(canonical)?;
    Ok(file_identity_from_metadata(&meta, canonical))
}

#[cfg(any(feature = "cuda", test))]
fn ancestor_identities(canonical: &Path) -> PipelineResult<Vec<FileIdentity>> {
    let mut ids = Vec::new();
    for ancestor in canonical.ancestors() {
        if ancestor.as_os_str().is_empty() {
            continue;
        }
        ids.push(file_identity(ancestor)?);
    }
    ids.reverse();
    Ok(ids)
}

#[cfg(any(feature = "cuda", test))]
impl PinnedOutputDir {
    #[cfg(unix)]
    fn open_pinned(canonical: PathBuf) -> PipelineResult<(Self, FileIdentity)> {
        let dir = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECTORY | O_NOFOLLOW)
            .open(&canonical)?;
        let meta = dir.metadata()?;
        if !meta.is_dir() {
            return Err(format!(
                "--warm-blocks output path {} is not a directory",
                canonical.display()
            )
            .into());
        }
        let id = file_identity_from_metadata(&meta, &canonical);
        Ok((Self { dir }, id))
    }

    #[cfg(not(unix))]
    fn open_pinned(canonical: PathBuf) -> PipelineResult<(Self, FileIdentity)> {
        let meta = fs::metadata(&canonical)?;
        if !meta.is_dir() {
            return Err(format!(
                "--warm-blocks output path {} is not a directory",
                canonical.display()
            )
            .into());
        }
        let id = file_identity_from_metadata(&meta, &canonical);
        Ok((Self { path: canonical }, id))
    }

    fn create_exclusive_file(&self, leaf: &OsStr) -> PipelineResult<File> {
        #[cfg(unix)]
        {
            let c_name = CString::new(leaf.as_bytes())?;
            // SAFETY: `self.dir` is an open directory fd and `c_name` is a valid NUL-terminated path.
            let fd = unsafe {
                openat(
                    self.dir.as_raw_fd(),
                    c_name.as_ptr(),
                    O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                    0o644 as c_uint,
                )
            };
            if fd < 0 {
                return Err(IoError::last_os_error().into());
            }
            // SAFETY: `openat` returned a newly opened owned file descriptor.
            Ok(unsafe { File::from_raw_fd(fd) })
        }
        #[cfg(not(unix))]
        {
            Ok(OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(self.path.join(leaf))?)
        }
    }

    fn write_exclusive(&self, file_name: &str, bytes: &[u8]) -> PipelineResult<()> {
        let mut file = self.create_exclusive_file(OsStr::new(file_name))?;
        file.write_all(bytes)?;
        Ok(())
    }
}

#[cfg(any(feature = "cuda", test))]
fn resolve_path_strict(path: &Path) -> PipelineResult<ResolvedPath> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()?.join(path)
    };
    let mut current = PathBuf::new();
    let mut absent_tail: Vec<OsString> = Vec::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => current.push(prefix.as_os_str()),
            Component::RootDir => current.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !absent_tail.is_empty() {
                    return Err(format!(
                        "--warm-blocks rejects ambiguous '..' after absent path component: {}",
                        path.display()
                    )
                    .into());
                }
                current = fs::canonicalize(&current)?;
                let _ = current.pop();
            }
            Component::Normal(name) => {
                if !absent_tail.is_empty() {
                    absent_tail.push(name.to_os_string());
                    continue;
                }
                let next = current.join(name);
                match fs::symlink_metadata(&next) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        current = fs::canonicalize(&next).map_err(|_| {
                            format!(
                                "--warm-blocks rejects dangling symlink in path: {}",
                                next.display()
                            )
                        })?;
                    }
                    Ok(_) => {
                        current = fs::canonicalize(&next)?;
                    }
                    Err(error) if error.kind() == ErrorKind::NotFound => {
                        absent_tail.push(name.to_os_string());
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        }
    }
    let exists = absent_tail.is_empty();
    let ancestors = ancestor_identities(&current)?;
    let mut full = current;
    for part in &absent_tail {
        full.push(part);
    }
    Ok(ResolvedPath {
        full,
        exists,
        ancestors,
        missing_suffix: absent_tail,
    })
}

#[cfg(any(feature = "cuda", test))]
fn open_validated_read(path: &Path) -> PipelineResult<(ResolvedPath, File, FileIdentity)> {
    let resolved = resolve_path_strict(path)?;
    if !resolved.exists {
        return Err(format!(
            "--warm-blocks requires an existing regular file for read path: {}",
            path.display()
        )
        .into());
    }
    if !fs::metadata(&resolved.full)?.is_file() {
        return Err(format!(
            "--warm-blocks requires a regular file for read path: {}",
            path.display()
        )
        .into());
    }
    #[cfg(unix)]
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
        .open(&resolved.full)?;
    #[cfg(not(unix))]
    let file = File::open(&resolved.full)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(format!(
            "--warm-blocks requires a regular file for read path: {}",
            path.display()
        )
        .into());
    }
    let id = file_identity_from_metadata(&meta, &resolved.full);
    if resolved.identity() != Some(&id) {
        return Err(format!(
            "--warm-blocks read path changed during preflight validation: {}",
            path.display()
        )
        .into());
    }
    Ok((resolved, file, id))
}

#[cfg(any(feature = "cuda", test))]
fn read_pinned_file(mut file: File) -> PipelineResult<Vec<u8>> {
    let mut bytes = Vec::new();
    if let Ok(meta) = file.metadata() {
        if let Ok(len) = usize::try_from(meta.len()) {
            bytes.reserve(len);
        }
    }
    let _ = file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(any(feature = "cuda", test))]
fn validate_warm_specs(
    specs: &[WarmBlockSpec],
    elf: &Path,
    markers_out: Option<&Path>,
    perfetto: Option<&Path>,
) -> PipelineResult<ValidatedWarmPlan> {
    let mut read_paths = Vec::with_capacity(1 + specs.len() * 2);
    let mut read_identities = Vec::with_capacity(1 + specs.len() * 2);
    let mut read_labels = Vec::with_capacity(1 + specs.len() * 2);
    let mut read_parent_leaves = Vec::with_capacity(1 + specs.len() * 2);
    let mut open_read = |path: &Path, label: String| -> PipelineResult<File> {
        let (resolved, file, id) = open_validated_read(path)?;
        if let (Some(parent_id), Some(leaf)) = (
            resolved.parent_identity().cloned(),
            resolved.full.file_name(),
        ) {
            read_parent_leaves.push((parent_id, leaf.to_os_string()));
        }
        read_identities.push(id);
        read_labels.push(label);
        read_paths.push(resolved);
        Ok(file)
    };
    let elf_file = open_read(elf, format!("ELF {}", elf.display()))?;
    let mut request_reads = Vec::with_capacity(specs.len());
    for (index, spec) in specs.iter().enumerate() {
        let input_label = format!("request {index} input {}", spec.input.display());
        let expected_label = format!("request {index} expected {}", spec.expected.display());
        let input = open_read(&spec.input, input_label)?;
        let expected = open_read(&spec.expected, expected_label)?;
        request_reads.push((input, expected));
    }

    let mut outputs: Vec<Option<ResolvedPath>> = Vec::with_capacity(specs.len());
    for spec in specs {
        let Some(output) = &spec.output else {
            outputs.push(None);
            continue;
        };
        let resolved = resolve_path_strict(output)?;
        if resolved.exists {
            if !fs::metadata(&resolved.full)?.is_dir() {
                return Err(format!(
                    "--warm-blocks output path {} exists and is not a directory",
                    output.display()
                )
                .into());
            }
            if fs::read_dir(&resolved.full)?.next().is_some() {
                return Err(format!(
                    "--warm-blocks requires an empty output directory: {}",
                    output.display()
                )
                .into());
            }
        }
        if outputs
            .iter()
            .flatten()
            .any(|prev| resolved_overlaps(prev, &resolved))
        {
            return Err(format!(
                "--warm-blocks requires disjoint output directories per request: {}",
                output.display()
            )
            .into());
        }
        if read_paths
            .iter()
            .any(|read| resolved_overlaps(&resolved, read))
        {
            return Err(format!(
                "--warm-blocks output directory {} overlaps an input, expected, or ELF path",
                output.display()
            )
            .into());
        }
        outputs.push(Some(resolved));
    }

    let mut markers: Vec<Option<ResolvedPath>> = Vec::with_capacity(specs.len());
    markers.resize_with(specs.len(), || None);
    let mut perfettos: Vec<Option<ResolvedPath>> = Vec::with_capacity(specs.len());
    perfettos.resize_with(specs.len(), || None);
    for index in 0..specs.len() {
        for (is_marker, base) in [(true, markers_out), (false, perfetto)] {
            let Some(base) = base else {
                continue;
            };
            let candidate = request_artifact_path(base, index, specs.len());
            let resolved = resolve_path_strict(&candidate)?;
            if resolved.exists {
                if resolved
                    .identity()
                    .is_some_and(|id| read_identities.contains(id))
                {
                    return Err(format!(
                        "--warm-blocks trace path {} aliases an input, expected, or ELF file",
                        candidate.display()
                    )
                    .into());
                }
                return Err(format!(
                    "--warm-blocks requires a fresh non-existent trace destination: {}",
                    candidate.display()
                )
                .into());
            }
            if resolved.full.file_name().is_none() {
                return Err(format!(
                    "--warm-blocks trace path has no leaf file name: {}",
                    candidate.display()
                )
                .into());
            }
            if read_paths
                .iter()
                .any(|read| resolved_overlaps(&resolved, read))
            {
                return Err(format!(
                    "--warm-blocks trace path {} collides with an input, expected, or ELF path",
                    candidate.display()
                )
                .into());
            }
            if outputs
                .iter()
                .flatten()
                .any(|out| resolved_overlaps(&resolved, out))
            {
                return Err(format!(
                    "--warm-blocks trace path {} overlaps a request output directory",
                    candidate.display()
                )
                .into());
            }
            if markers
                .iter()
                .flatten()
                .chain(perfettos.iter().flatten())
                .any(|prev| resolved_overlaps(prev, &resolved))
            {
                return Err(format!(
                    "--warm-blocks trace path {} collides with another trace destination",
                    candidate.display()
                )
                .into());
            }
            if is_marker {
                markers[index] = Some(resolved);
            } else {
                perfettos[index] = Some(resolved);
            }
        }
    }
    Ok(ValidatedWarmPlan {
        elf: elf_file,
        request_reads,
        read_paths,
        read_identities,
        read_labels,
        read_parent_leaves,
        outputs,
        markers,
        perfettos,
    })
}

#[cfg(any(feature = "cuda", test))]
fn pin_trace_parent(
    resolved_full: &Path,
    read_parent_leaves: &[(FileIdentity, OsString)],
    pinned_outputs: &[Option<PinnedOutputPlan>],
    trace_parent_leaves: &mut Vec<(FileIdentity, OsString)>,
) -> PipelineResult<PinnedTraceParent> {
    let parent = resolved_full.parent().ok_or_else(|| {
        format!(
            "--warm-blocks trace path has no parent directory: {}",
            resolved_full.display()
        )
    })?;
    let leaf = resolved_full.file_name().ok_or_else(|| {
        format!(
            "--warm-blocks trace path has no leaf file name: {}",
            resolved_full.display()
        )
    })?;
    if !parent.exists() {
        fs::create_dir_all(parent)?;
    }
    let canonical_parent = fs::canonicalize(parent)?;
    let parent_ancestors = ancestor_identities(&canonical_parent)?;
    let (pinned, parent_id) = PinnedOutputDir::open_pinned(canonical_parent.clone())?;
    if pinned_outputs
        .iter()
        .flatten()
        .any(|out| out.dir_id == parent_id || parent_ancestors.contains(&out.dir_id))
    {
        return Err(format!(
            "--warm-blocks trace destination {} lies inside a request output directory",
            canonical_parent.join(leaf).display()
        )
        .into());
    }
    let target = canonical_parent.join(leaf);
    match fs::symlink_metadata(&target) {
        Ok(_) => {
            return Err(format!(
                "--warm-blocks requires a fresh non-existent trace destination: {}",
                target.display()
            )
            .into());
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let key = (parent_id, leaf.to_os_string());
    if read_parent_leaves.contains(&key) {
        return Err(format!(
            "--warm-blocks trace destination {} aliases a read path",
            target.display()
        )
        .into());
    }
    if trace_parent_leaves.contains(&key) {
        return Err(format!(
            "--warm-blocks trace destination {} collides with another trace destination",
            target.display()
        )
        .into());
    }
    trace_parent_leaves.push(key);
    Ok(PinnedTraceParent {
        pinned,
        canonical_parent,
        leaf: leaf.to_os_string(),
    })
}

#[cfg(any(feature = "cuda", test))]
fn create_reserved_trace(
    parent: &PinnedTraceParent,
    read_identities: &[FileIdentity],
    reserved_identities: &mut Vec<FileIdentity>,
    created_files: &mut Vec<PathBuf>,
) -> PipelineResult<(PathBuf, File)> {
    let target = parent.canonical_parent.join(&parent.leaf);
    let file = parent
        .pinned
        .create_exclusive_file(&parent.leaf)
        .map_err(|error| {
            format!(
                "--warm-blocks failed to reserve fresh trace destination {}: {error}",
                target.display()
            )
        })?;
    created_files.push(target.clone());
    let id = file_identity_from_metadata(&file.metadata()?, &target);
    if read_identities.contains(&id) || reserved_identities.contains(&id) {
        return Err(format!(
            "--warm-blocks trace destination {} aliases another file identity",
            target.display()
        )
        .into());
    }
    reserved_identities.push(id);
    Ok((target, file))
}

#[cfg(all(unix, any(feature = "cuda", test)))]
fn regular_file_identity(fd: BorrowedFd<'_>) -> PipelineResult<Option<FileIdentity>> {
    let owned = match fd.try_clone_to_owned() {
        Ok(owned) => owned,
        Err(error) if error.raw_os_error() == Some(EBADF) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let meta = File::from(owned).metadata()?;
    Ok(meta.is_file().then(|| FileIdentity(meta.dev(), meta.ino())))
}

#[cfg(all(unix, any(feature = "cuda", test)))]
impl StdStreamIdentities {
    fn from_streams(stdout: &impl AsFd, stderr: &impl AsFd) -> PipelineResult<Self> {
        Ok(Self {
            stdout: regular_file_identity(stdout.as_fd())?,
            stderr: regular_file_identity(stderr.as_fd())?,
        })
    }
}

#[cfg(feature = "cuda")]
fn process_std_stream_identities() -> PipelineResult<StdStreamIdentities> {
    #[cfg(unix)]
    {
        StdStreamIdentities::from_streams(&stdout(), &stderr())
    }
    #[cfg(not(unix))]
    {
        Ok(StdStreamIdentities::default())
    }
}

#[cfg(any(feature = "cuda", test))]
fn reject_std_stream_read_aliases(
    plan: &ValidatedWarmPlan,
    streams: &StdStreamIdentities,
) -> PipelineResult<()> {
    for (stream_name, stream_id) in [
        ("stdout", streams.stdout.as_ref()),
        ("stderr", streams.stderr.as_ref()),
    ] {
        let Some(stream_id) = stream_id else {
            continue;
        };
        if let Some((_, read_label)) = plan
            .read_identities
            .iter()
            .zip(&plan.read_labels)
            .find(|(read_id, _)| *read_id == stream_id)
        {
            return Err(format!("--warm-blocks {stream_name} aliases {read_label}").into());
        }
    }
    Ok(())
}

#[cfg(test)]
fn reserve_warm_destinations(
    specs: &[WarmBlockSpec],
    elf: &Path,
    markers_out: Option<&Path>,
    perfetto: Option<&Path>,
) -> PipelineResult<ReservedWarmPlan> {
    let plan = validate_warm_specs(specs, elf, markers_out, perfetto)?;
    reserve_warm_plan(plan, &StdStreamIdentities::default())
}

#[cfg(any(feature = "cuda", test))]
fn reserve_warm_plan(
    plan: ValidatedWarmPlan,
    std_streams: &StdStreamIdentities,
) -> PipelineResult<ReservedWarmPlan> {
    reject_std_stream_read_aliases(&plan, std_streams)?;
    let request_count = plan.request_reads.len();
    let mut pinned_outputs: Vec<Option<PinnedOutputPlan>> = Vec::with_capacity(request_count);
    for output_plan in plan.outputs {
        let Some(resolved) = output_plan else {
            pinned_outputs.push(None);
            continue;
        };
        if !resolved.full.exists() {
            fs::create_dir_all(&resolved.full)?;
        }
        let canonical = fs::canonicalize(&resolved.full)?;
        if fs::read_dir(&canonical)?.next().is_some() {
            return Err(format!(
                "--warm-blocks requires an empty output directory: {}",
                canonical.display()
            )
            .into());
        }
        let ancestors = ancestor_identities(&canonical)?;
        let (pinned, dir_id) = PinnedOutputDir::open_pinned(canonical.clone())?;
        let overlaps_read = plan.read_identities.contains(&dir_id)
            || plan
                .read_paths
                .iter()
                .any(|read| read.ancestors.contains(&dir_id));
        let overlaps_output = pinned_outputs.iter().flatten().any(|prev| {
            prev.dir_id == dir_id
                || prev.ancestors.contains(&dir_id)
                || ancestors.contains(&prev.dir_id)
        });
        if overlaps_read || overlaps_output {
            return Err(format!(
                "--warm-blocks output directory {} aliases another filesystem identity",
                canonical.display()
            )
            .into());
        }
        pinned_outputs.push(Some(PinnedOutputPlan {
            pinned,
            dir_id,
            ancestors,
        }));
    }

    let mut trace_parent_leaves: Vec<(FileIdentity, OsString)> = Vec::new();
    let mut pinned_markers = Vec::with_capacity(request_count);
    for marker_plan in plan.markers {
        pinned_markers.push(
            marker_plan
                .map(|resolved| {
                    pin_trace_parent(
                        &resolved.full,
                        &plan.read_parent_leaves,
                        &pinned_outputs,
                        &mut trace_parent_leaves,
                    )
                })
                .transpose()?,
        );
    }
    let mut pinned_perfettos = Vec::with_capacity(request_count);
    for perfetto_plan in plan.perfettos {
        pinned_perfettos.push(
            perfetto_plan
                .map(|resolved| {
                    pin_trace_parent(
                        &resolved.full,
                        &plan.read_parent_leaves,
                        &pinned_outputs,
                        &mut trace_parent_leaves,
                    )
                })
                .transpose()?,
        );
    }

    let mut created_files = Vec::new();
    let mut reserved_identities: Vec<FileIdentity> = pinned_outputs
        .iter()
        .flatten()
        .map(|out| out.dir_id.clone())
        .collect();
    let reserved = (|| -> PipelineResult<Vec<ReservedWarmRequest>> {
        let mut out = Vec::with_capacity(request_count);
        for (((input, expected), output_plan), (marker_parent, perfetto_parent)) in plan
            .request_reads
            .into_iter()
            .zip(pinned_outputs)
            .zip(pinned_markers.into_iter().zip(pinned_perfettos))
        {
            let markers = marker_parent
                .map(|parent| {
                    create_reserved_trace(
                        &parent,
                        &plan.read_identities,
                        &mut reserved_identities,
                        &mut created_files,
                    )
                    .map(|(_, file)| file)
                })
                .transpose()?;
            let perfetto = perfetto_parent
                .map(|parent| {
                    create_reserved_trace(
                        &parent,
                        &plan.read_identities,
                        &mut reserved_identities,
                        &mut created_files,
                    )
                })
                .transpose()?;
            out.push(ReservedWarmRequest {
                input,
                expected,
                output: output_plan.map(|plan| plan.pinned),
                markers,
                perfetto,
            });
        }
        Ok(out)
    })();
    let requests = match reserved {
        Ok(requests) => requests,
        Err(error) => {
            for path in created_files {
                let _ = fs::remove_file(path);
            }
            return Err(error);
        }
    };
    Ok(ReservedWarmPlan {
        elf: plan.elf,
        requests,
    })
}

fn parse_suite(value: &str) -> Result<HashSuite, &'static str> {
    match value {
        "sha3_256" => Ok(HashSuite::Sha3_256),
        "keccak256" => Ok(HashSuite::Keccak256),
        _ => Err("expected sha3_256 or keccak256"),
    }
}

impl FlatArgs {
    fn configuration(&self) -> PipelineResult<Configuration> {
        Ok(match self.configuration_mask {
            Some(mask) => Configuration::from_mask(mask).ok_or("invalid --configuration-mask")?,
            None if self.release => RV64IM_ALL_XBIGINT,
            None => RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint),
        })
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, PartialEq, Eq)]
enum CudaScout {
    Stream,
    Whole(ScoutRetention),
}

#[cfg(any(feature = "cuda", test))]
impl FlatArgs {
    fn cuda_scout(&self, configuration: Configuration) -> CudaScout {
        if self.cuda
            && self.release
            && configuration == RV64IM_ALL_XBIGINT
            && self.log_t == 26
            && !self.retain_scout
            && !self.no_retain_scout
            && self.retain_scout_max_bytes.is_none()
        {
            CudaScout::Stream
        } else {
            CudaScout::Whole(self.scout_retention())
        }
    }

    fn scout_retention(&self) -> ScoutRetention {
        if !self.cuda || (self.no_retain_scout && !self.retain_scout) {
            ScoutRetention::Disabled
        } else {
            let max_bytes = self
                .retain_scout_max_bytes
                .unwrap_or(DEFAULT_SCOUT_RETENTION_MAX_BYTES);
            ScoutRetention::Bounded { max_bytes }
        }
    }
}

struct FlatRun<'a> {
    started: Instant,
    startup: SpanProfiler,
    guard: DefaultGuard,
    retention: ScoutRetentionOutcome,
    output: Option<&'a Path>,
    perfetto: Option<&'a Path>,
    baseline: Option<VecDeque<BaselineChunk>>,
    markers: Option<BufWriter<File>>,
}

enum FlatSource<'a> {
    Live(Box<ProgramRequest<'a>>),
    #[cfg(feature = "cuda")]
    Scouted(Box<ScoutedBlock<'a>>),
}

fn admit_flat(
    configuration: Configuration,
    suite: HashSuite,
    release: bool,
) -> PipelineResult<Admission> {
    if release {
        let row = rows::scoped_eth_block_for(configuration, suite)?;
        return Ok(Admission::admit(
            DescriptorPolicy::release(),
            &row.encode(),
        )?);
    }
    if suite != HashSuite::Sha3_256 {
        return Err("experimental continuation rows require --suite sha3_256".into());
    }
    let row = rows::continuation_advice_benchmark(configuration)?;
    Ok(Admission::admit(
        DescriptorPolicy::experimental(),
        &row.encode(),
    )?)
}

#[cfg(feature = "cuda")]
impl WarmFlatArgs {
    fn configuration(&self) -> PipelineResult<Configuration> {
        Ok(match self.configuration_mask {
            Some(mask) => Configuration::from_mask(mask).ok_or("invalid --configuration-mask")?,
            None if self.release => RV64IM_ALL_XBIGINT,
            None => RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint),
        })
    }

    fn is_strict_cuda_stream(&self, configuration: Configuration) -> bool {
        self.cuda
            && self.release
            && configuration == RV64IM_ALL_XBIGINT
            && self.log_t == 26
            && !self.retain_scout
            && !self.no_retain_scout
            && self.retain_scout_max_bytes.is_none()
    }
}

#[cfg(feature = "cuda")]
struct WarmRunConfig {
    suite: HashSuite,
    release: bool,
    log_t: u8,
    phase_bytes: usize,
}

#[cfg(feature = "cuda")]
fn run_flat_warm_cli(argv: Vec<OsString>) -> PipelineResult<()> {
    let args = WarmFlatArgs::try_parse_from(argv)?;
    if args.verify_parity {
        return Err("--warm-blocks does not support --verify-parity".into());
    }
    if env::var_os("BINARY_JOLT_VRAM_FILE").is_some_and(|path| !path.is_empty()) {
        return Err(
            "--warm-blocks refuses BINARY_JOLT_VRAM_FILE process-wide VRAM audit mode".into(),
        );
    }
    let configuration = args.configuration()?;
    let specs = parse_warm_blocks(&args.warm_blocks)?;
    let plan = validate_warm_specs(
        &specs,
        &args.elf,
        args.markers_out.as_deref(),
        args.perfetto.as_deref(),
    )?;
    if !args.is_strict_cuda_stream(configuration) {
        return Err(
            "--warm-blocks requires the strict release CUDA stream route (--release --cuda --log-t 26)"
                .into(),
        );
    }
    let std_streams = process_std_stream_identities()?;
    let reserved = reserve_warm_plan(plan, &std_streams)?;
    let WarmFlatArgs {
        elf,
        suite,
        release,
        log_t,
        phase_bytes,
        warm_blocks,
        markers_out,
        perfetto,
        ..
    } = args;
    // Drop raw CLI path groups before runner setup and the request loop.
    drop(elf);
    drop(specs);
    drop(warm_blocks);
    drop(markers_out);
    drop(perfetto);
    let config = WarmRunConfig {
        suite,
        release,
        log_t,
        phase_bytes,
    };
    run_flat_warm_cuda(config, configuration, reserved)?;
    Ok(())
}

fn encode_postcard_varint(mut value: usize) -> ([u8; 10], usize) {
    let mut buf = [0_u8; 10];
    let mut len = 0_usize;
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            buf[len] = byte;
            len += 1;
            break;
        }
        buf[len] = byte | 0x80;
        len += 1;
    }
    (buf, len)
}

fn read_framed_advice(path: &Path) -> Result<Vec<u8>, String> {
    let mut file = File::open(path).map_err(|error| error.to_string())?;
    let expected = file
        .metadata()
        .ok()
        .and_then(|meta| usize::try_from(meta.len()).ok());
    if let Some(len) = expected {
        let (prefix, prefix_len) = encode_postcard_varint(len);
        let mut framed = Vec::new();
        if prefix_len
            .checked_add(len)
            .is_some_and(|total| framed.try_reserve_exact(total).is_ok())
        {
            framed.extend_from_slice(&prefix[..prefix_len]);
            let read = file
                .read_to_end(&mut framed)
                .map_err(|error| error.to_string())?;
            if read == len {
                return Ok(framed);
            }
            return postcard::to_stdvec(&framed[prefix_len..]).map_err(|error| error.to_string());
        }
    }
    let mut input = Vec::new();
    let _ = file
        .read_to_end(&mut input)
        .map_err(|error| error.to_string())?;
    postcard::to_stdvec(&input).map_err(|error| error.to_string())
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
struct CancelAndJoin<'scope, 'a> {
    cancel: &'a AtomicBool,
    handle: Option<ScopedJoinHandle<'scope, ()>>,
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
impl CancelAndJoin<'_, '_> {
    fn finish(mut self) -> Result<(), &'static str> {
        self.cancel.store(true, Ordering::Release);
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        handle.join().map_err(|payload| {
            dispose_panic_payload(payload);
            "native compiler warmup thread panicked"
        })
    }
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
impl Drop for CancelAndJoin<'_, '_> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            if let Err(payload) = handle.join() {
                dispose_panic_payload(payload);
            }
        }
    }
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
fn run_with_compiler_warmup<T, W, F>(enabled: bool, warm_compiler: W, body: F) -> PipelineResult<T>
where
    W: FnOnce(&AtomicBool) + Send,
    F: FnOnce() -> PipelineResult<T>,
{
    let cancel = AtomicBool::new(false);
    thread::scope(|scope| {
        let clang_warm = CancelAndJoin {
            cancel: &cancel,
            handle: enabled
                .then(|| {
                    let cancel = &cancel;
                    Builder::new()
                        .name("jolt-clang-warm".into())
                        .spawn_scoped(scope, move || warm_compiler(cancel))
                        .ok()
                })
                .flatten(),
        };
        let result = body();
        let warm_result = clang_warm.finish();
        match (result, warm_result) {
            (Ok(value), Ok(())) => Ok(value),
            (Ok(_), Err(msg)) => Err(msg.into()),
            (Err(error), Ok(())) => Err(error),
            (Err(error), Err(msg)) => Err(format!("{error}; {msg}").into()),
        }
    })
}

fn join_reader(
    handle: IoResult<ScopedJoinHandle<'_, Result<Vec<u8>, String>>>,
    panic_message: &'static str,
) -> PipelineResult<Vec<u8>> {
    let handle = handle?;
    if let Ok(result) = handle.join() {
        result.map_err(Into::into)
    } else {
        Err(panic_message.into())
    }
}

struct FlatInputs<T> {
    program: Vec<u8>,
    advice: Vec<u8>,
    expected_raw: Vec<u8>,
    foreground: T,
}

fn load_flat_inputs<E, A, X, F, T>(
    read_elf: E,
    read_advice: A,
    read_expected: X,
    prepare_foreground: F,
) -> PipelineResult<FlatInputs<T>>
where
    E: FnOnce() -> Result<Vec<u8>, String> + Send,
    A: FnOnce() -> Result<Vec<u8>, String> + Send,
    X: FnOnce() -> Result<Vec<u8>, String> + Send,
    F: FnOnce() -> PipelineResult<T>,
{
    thread::scope(|scope| {
        let elf_handle = Builder::new().spawn_scoped(scope, read_elf);
        let advice_handle = Builder::new().spawn_scoped(scope, read_advice);
        let expected_handle = Builder::new().spawn_scoped(scope, read_expected);
        let foreground = prepare_foreground();
        let expected = join_reader(expected_handle, "expected-output reader thread panicked");
        let advice = join_reader(advice_handle, "advice reader thread panicked");
        let program = join_reader(elf_handle, "ELF reader thread panicked");
        let foreground = foreground?;
        let expected_raw = expected?;
        let advice = advice?;
        let program = program?;
        Ok(FlatInputs {
            program,
            advice,
            expected_raw,
            foreground,
        })
    })
}

fn try_run_flat(argv: &[OsString], started: Instant) -> PipelineResult<bool> {
    if argv.first().is_none_or(|arg| arg != "--flat") {
        return Ok(false);
    }
    let startup = SpanProfiler::default();
    let guard = startup.scoped_prefix("continuation.block.pre.");
    let cli = info_span!("continuation.block.pre.cli").entered();
    let args = FlatArgs::try_parse_from(argv)?;
    let configuration = args.configuration()?;
    drop(cli);

    let dispatch = dispatcher::get_default(Clone::clone);
    let load_inputs = || {
        load_flat_inputs(
            || {
                dispatcher::with_default(&dispatch, || {
                    info_span!("continuation.block.pre.elf_read")
                        .in_scope(|| fs::read(&args.elf).map_err(|error| error.to_string()))
                })
            },
            || {
                dispatcher::with_default(&dispatch, || {
                    info_span!("continuation.block.pre.advice")
                        .in_scope(|| read_framed_advice(&args.input))
                })
            },
            || {
                dispatcher::with_default(&dispatch, || {
                    info_span!("continuation.block.pre.expected")
                        .in_scope(|| fs::read(&args.expected).map_err(|error| error.to_string()))
                })
            },
            || {
                #[cfg(feature = "cuda")]
                if args.cuda {
                    info_span!("continuation.block.pre.pool")
                        .in_scope(pool::configure_cuda_pool)?;
                }
                info_span!("continuation.block.pre.admission")
                    .in_scope(|| admit_flat(configuration, args.suite, args.release))
            },
        )
    };
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    let loaded = run_with_compiler_warmup(
        env::var_os("BINARY_JOLT_DISABLE_NATIVE_SCOUT")
            .is_none_or(|value| value.is_empty() || value == "0"),
        |cancel| {
            NativeSegmentProgram::warm_compiler_identity_until(
                NativeSegmentOptions::default(),
                cancel,
            );
        },
        load_inputs,
    )?;
    #[cfg(not(all(unix, any(target_arch = "aarch64", target_arch = "x86_64"))))]
    let loaded = load_inputs()?;
    let FlatInputs {
        program,
        advice,
        expected_raw,
        foreground: admission,
    } = loaded;
    let expected_output = expected_output_bytes(&expected_raw, args.phase_bytes)?;
    let markers = {
        let _span = info_span!("continuation.block.pre.output").entered();
        if let Some(output) = &args.output {
            fs::create_dir_all(output)?;
        }
        args.markers_out
            .as_deref()
            .map(open_marker_sink)
            .transpose()?
    };
    let request = info_span!("continuation.block.pre.request").in_scope(|| ProgramRequest {
        program,
        public_input: Vec::new(),
        advice: &advice,
        chunk_cap: 256,
        expected_output,
        memory: ETHEREUM_BLOCK_MEMORY,
        configuration,
        log_T: args.log_t,
        ram: Default::default(),
        replay_cuts: None,
    });
    let baseline = if args.verify_parity {
        let _span = info_span!("continuation.block.pre.parity").entered();
        Some(cpu_baseline(request.clone(), &admission)?)
    } else {
        None
    };

    let run = FlatRun {
        started,
        startup,
        guard,
        retention: ScoutRetentionOutcome::Disabled,
        output: args.output.as_deref(),
        perfetto: args.perfetto.as_deref(),
        baseline,
        markers,
    };
    #[cfg(feature = "cuda")]
    if args.cuda {
        let scout = args.cuda_scout(configuration);
        run_flat_cuda(request, &admission, args.release, scout, run)?;
        return Ok(true);
    }
    #[cfg(not(feature = "cuda"))]
    if args.cuda {
        return Err("prove_block --flat --cuda requires building with --features cuda".into());
    }

    run_flat_with_backend(
        FlatSource::Live(Box::new(request)),
        &admission,
        &CpuBackend,
        "cpu_stream",
        run,
    )?;
    Ok(true)
}

#[cfg(feature = "cuda")]
struct WarmRequestContext<'a> {
    req_started: Instant,
    startup: SpanProfiler,
    guard: DefaultGuard,
    profiler: &'a SpanProfiler,
    output: Option<&'a PinnedOutputDir>,
    perfetto: Option<(PathBuf, File)>,
    markers: Option<BufWriter<File>>,
}

#[cfg(feature = "cuda")]
fn run_flat_warm_cuda(
    config: WarmRunConfig,
    configuration: Configuration,
    reserved: ReservedWarmPlan,
) -> PipelineResult<()> {
    pool::configure_cuda_pool()?;
    let ReservedWarmPlan { elf, requests } = reserved;
    let program = read_pinned_file(elf)?;
    let admission = admit_flat(configuration, config.suite, config.release)?;
    let profiler = SpanProfiler::install()?;
    let init_started = Instant::now();
    let mut runner = WarmProgramRunner::new(
        program,
        ETHEREUM_BLOCK_MEMORY,
        configuration,
        admission,
        config.log_t,
        25,
    )?;
    let runner_init_ms = init_started.elapsed().as_secs_f64() * 1e3;
    struct ProfilerResetGuard<'a> {
        profiler: &'a SpanProfiler,
        fault: &'a mut Option<String>,
    }
    impl Drop for ProfilerResetGuard<'_> {
        fn drop(&mut self) {
            let timeout = Duration::from_millis(WARM_FAULT_TEARDOWN_TIMEOUT_MS);
            let _watchdog = arm_warm_teardown_watchdog(timeout).ok();
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| self.profiler.reset())) {
                swallow_cleanup_panic(payload);
                let _ = self
                    .fault
                    .get_or_insert_with(|| "profiler reset panicked".to_owned());
            }
        }
    }

    profiler.reset();
    for (request_index, destination) in requests.into_iter().enumerate() {
        let req_started = Instant::now();
        let mut profiler_fault = None;
        let request_result = {
            let _profiler_reset = ProfilerResetGuard {
                profiler: &profiler,
                fault: &mut profiler_fault,
            };
            let startup = SpanProfiler::default();
            let guard = startup.scoped_prefix("continuation.block.pre.");
            let ReservedWarmRequest {
                input,
                expected,
                output,
                markers,
                perfetto,
            } = destination;
            let advice = {
                let input = info_span!("continuation.block.pre.input")
                    .in_scope(|| read_pinned_file(input))?;
                info_span!("continuation.block.pre.advice")
                    .in_scope(|| postcard::to_stdvec(&input))?
            };
            let expected_output = {
                let _span = info_span!("continuation.block.pre.expected").entered();
                expected_output_bytes(&read_pinned_file(expected)?, config.phase_bytes)?
            };
            let markers = markers.map(BufWriter::new);
            let admission = runner.admission().clone();
            let input = WarmBlockInput {
                public_input: Vec::new(),
                advice: &advice,
                expected_output,
                chunk_cap: 256,
                ram: Default::default(),
            };
            runner.with_release_stream(input, |block, proving| {
                run_warm_request_with_backend(
                    block,
                    &admission,
                    proving,
                    "strict_release_cuda_stream",
                    WarmRequestContext {
                        req_started,
                        startup,
                        guard,
                        profiler: &profiler,
                        output: output.as_ref(),
                        perfetto,
                        markers,
                    },
                )
            })
        };
        if let Some(message) = profiler_fault {
            return Err(match request_result {
                Err(error) => format!("{error}; {message}").into(),
                Ok(_) => message.into(),
            });
        }
        let (mut summary, teardown) = request_result?;
        let request_wall = req_started.elapsed();
        summary["request_index"] = json!(request_index);
        summary["warm"] = json!(request_index > 0);
        summary["runner_init_ms"] = json!(runner_init_ms);
        summary["teardown_ms"] = json!(teardown.as_secs_f64() * 1e3);
        summary["request_wall_ms"] = json!(request_wall.as_secs_f64() * 1e3);
        println!("{summary}");
    }
    let _watchdog = arm_warm_teardown_watchdog(Duration::from_millis(WARM_TEARDOWN_TIMEOUT_MS))?;
    runner.finish()?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn run_warm_request_with_backend(
    block: ScoutedBlock<'_>,
    admission: &Admission,
    proving: &impl ProvingBackend,
    route: &str,
    ctx: WarmRequestContext<'_>,
) -> PipelineResult<Value> {
    let WarmRequestContext {
        req_started,
        startup,
        guard,
        profiler,
        output,
        perfetto,
        mut markers,
    } = ctx;
    profiler.reset();
    drop(guard);
    let started = Instant::now();
    let init = info_span!("continuation.block.init").entered();
    let mut chunks = 0_usize;
    let mut certificates = 0_usize;
    let run_id = env::var("BINARY_JOLT_VRAM_RUN").unwrap_or_default();
    let mut observe = |timing: BlockChunkTiming, wire: BlockChunkWire<'_>| {
        write_warm_chunk_artifacts(output, timing.index, &wire)?;
        if wire.certificate.is_some() {
            certificates += 1;
        }
        chunks += 1;
        println!("{}", flat_chunk_record(timing, None));
        Ok(())
    };
    let mut emit_marker = |row: Value| {
        if let Some(sink) = markers.as_mut() {
            writeln!(sink, "{row}")?;
            sink.flush()?;
        }
        if row["kind"] == "exclusive_summary" || row["kind"] == "runner_failure" {
            println!("{row}");
        }
        Ok(())
    };
    drop(init);
    block.prove_with_backend_markers(
        admission,
        proving,
        &run_id,
        "prove_block",
        route,
        &mut observe,
        &mut emit_marker,
    )?;
    let elapsed = started.elapsed();
    let mut profile = profiler.finish(elapsed);
    let mut pre = startup.finish(started.duration_since(req_started));
    let process_lifetime_max_phys_kib = [
        pre.take_process_lifetime_peak_kib(),
        profile.take_process_lifetime_peak_kib(),
        sample_proc()
            .ok()
            .and_then(|snap| snap.lifetime_max_phys_bytes)
            .map(|bytes| bytes / KIB),
    ]
    .into_iter()
    .flatten()
    .max();
    let mut summary = json!({
        "kind": "block_flat",
        "retained_scout": false,
        "scout_retention": retention_json(ScoutRetentionOutcome::Disabled),
        "pre_prove_ms": pre.prove_ms,
        "pre_prove_spans": pre.spans_json(),
        "pre_prove_unaccounted_ms": pre.unaccounted_ms,
        "pre_prove_overlap_ms": pre.overlap_ms,
        "process_lifetime_max_phys_kib": process_lifetime_max_phys_kib,
        "route": route,
        "threads": rayon::current_num_threads(),
        "chunks": chunks,
        "certificates": certificates,
        "join_verified": true,
        "elapsed_seconds": elapsed.as_secs_f64(),
    });
    if let Some((path, file)) = perfetto {
        Profile::write_perfetto_profiles_to(file, &[&pre, &profile])?;
        summary["perfetto_trace"] = json!(path);
    }
    profile.add_to(&mut summary)?;
    Ok(summary)
}

#[cfg(feature = "cuda")]
fn run_flat_cuda(
    scout_request: ProgramRequest<'_>,
    admission: &Admission,
    release: bool,
    scout: CudaScout,
    mut run: FlatRun<'_>,
) -> PipelineResult<()> {
    let CudaScout::Whole(retention) = scout else {
        return scout_request.with_release_stream(admission, 25, |block, proving| {
            run_flat_with_backend(
                FlatSource::Scouted(Box::new(block)),
                admission,
                proving,
                "strict_release_cuda_stream",
                run,
            )
        });
    };
    let mut cuts = Vec::new();
    let mut advice_region = None;
    let log_t = scout_request.log_T;
    let warmup = std::thread::spawn(move || WarmPool::for_log_t(0, log_t));
    let configuration = scout_request.configuration;
    let advice_bytes = u64::try_from(scout_request.advice.len())?;
    let trace = TraceExponent::try_from(u64::from(log_t))?;
    let scout = scout_request.scout_for_proof(admission, retention, |prep, statement, cut| {
        if advice_region.is_none() {
            advice_region = Some(AdviceRegion::new(
                &statement.device.memory_layout,
                advice_bytes,
            )?);
        }
        let families = cut.family_descriptor(prep, statement, trace)?;
        if release || configuration == RELEASE_CONFIGURATION {
            virtual_operand_capability(&families)?;
        }
        cuts.push(AdvisedCut::new(&families, cut.snapshot_out_log_words()?)?);
        Ok(())
    });
    let warm = warmup
        .join()
        .map_err(|_| "CUDA device warmup thread panicked")?;
    let (execution, block) = scout?;
    let warm = warm?;
    run.retention = block.retention();
    if execution.device.panic {
        return Err("an advised terminal chunk must end at a SUCCESS halt".into());
    }
    let advice = advice_region.ok_or("admitted scout produced no cuts")?;
    if release || configuration == RELEASE_CONFIGURATION {
        let plan = info_span!("continuation.block.pre.plan").in_scope(|| {
            StrictReleaseStreamPlan::new(log_t, block.preprocessing(), advice, &cuts)
        })?;
        let device = info_span!("continuation.block.pre.device")
            .in_scope(|| CudaBackend::new_from_warm(&warm, plan.shape()))?;
        let proving =
            info_span!("continuation.block.pre.session").in_scope(|| plan.session(&device))?;
        if !info_span!("continuation.block.pre.image")
            .in_scope(|| proving.stage_image(block.preprocessing()))
        {
            return Err("the CUDA session could not stage the committed program image".into());
        }
        return run_flat_with_backend(
            FlatSource::Scouted(Box::new(block)),
            admission,
            &proving,
            "strict_release_cuda",
            run,
        );
    }
    let plan = info_span!("continuation.block.pre.plan")
        .in_scope(|| AdvisedWhirPlan::new(log_t, block.preprocessing(), advice, &cuts))?;
    let device = info_span!("continuation.block.pre.device")
        .in_scope(|| CudaBackend::new_from_warm(&warm, plan.shape()))?;
    let proving =
        info_span!("continuation.block.pre.session").in_scope(|| plan.session(&device))?;
    if !info_span!("continuation.block.pre.image")
        .in_scope(|| proving.device_session().stage_image(block.preprocessing()))
    {
        return Err("the CUDA session could not stage the committed program image".into());
    }
    run_flat_with_backend(
        FlatSource::Scouted(Box::new(block)),
        admission,
        &proving,
        "advised_whir",
        run,
    )
}

fn run_flat_with_backend(
    source: FlatSource<'_>,
    admission: &Admission,
    proving: &impl ProvingBackend,
    route: &str,
    run: FlatRun<'_>,
) -> PipelineResult<()> {
    let FlatRun {
        started: main_start,
        startup,
        guard,
        retention,
        output,
        perfetto,
        mut baseline,
        mut markers,
    } = run;
    let profiler = info_span!("continuation.block.pre.profiler").in_scope(SpanProfiler::install)?;
    drop(guard);
    let started = Instant::now();
    let init = info_span!("continuation.block.init").entered();
    let mut chunks = 0_usize;
    let mut certificates = 0_usize;
    let run_id = env::var("BINARY_JOLT_VRAM_RUN").unwrap_or_default();
    let mut observe = |timing: BlockChunkTiming, wire: BlockChunkWire<'_>| {
        write_chunk_artifacts(output, timing.index, &wire)?;
        let parity = compare_parity(baseline.as_mut(), &wire)?;
        if wire.certificate.is_some() {
            certificates += 1;
        }
        chunks += 1;
        println!("{}", flat_chunk_record(timing, parity));
        Ok(())
    };
    let mut emit_marker = |row: Value| {
        if let Some(sink) = markers.as_mut() {
            writeln!(sink, "{row}")?;
            sink.flush()?;
        }
        if row["kind"] == "exclusive_summary" || row["kind"] == "runner_failure" {
            println!("{row}");
        }
        Ok(())
    };
    drop(init);
    match source {
        #[cfg(feature = "cuda")]
        FlatSource::Scouted(block) => block.prove_with_backend_markers(
            admission,
            proving,
            &run_id,
            "prove_block",
            route,
            &mut observe,
            &mut emit_marker,
        )?,
        FlatSource::Live(request) => request.prove_with_backend_markers(
            admission,
            proving,
            &run_id,
            "prove_block",
            route,
            &mut observe,
            &mut emit_marker,
        )?,
    }
    let elapsed = started.elapsed();
    let profile = profiler.finish(elapsed);
    if let Some(remaining) = baseline {
        if !remaining.is_empty() {
            return Err("stream did not consume every CPU baseline chunk".into());
        }
    }
    let pre = startup.finish(started.duration_since(main_start));
    let mut summary = json!({
        "kind": "block_flat",
        "retained_scout": retention.is_retained(),
        "scout_retention": retention_json(retention),
        "pre_prove_ms": pre.prove_ms,
        "pre_prove_spans": pre.spans,
        "pre_prove_unaccounted_ms": pre.unaccounted_ms,
        "pre_prove_overlap_ms": pre.overlap_ms,
        "route": route,
        "threads": rayon::current_num_threads(),
        "chunks": chunks,
        "certificates": certificates,
        "join_verified": true,
        "elapsed_seconds": elapsed.as_secs_f64(),
    });
    if let Some(path) = perfetto {
        Profile::write_perfetto_profiles(path, &[&pre, &profile])?;
        summary["perfetto_trace"] = json!(path);
    }
    profile.add_to(&mut summary)?;
    println!("{summary}");
    Ok(())
}

fn retention_json(outcome: ScoutRetentionOutcome) -> Value {
    match outcome {
        ScoutRetentionOutcome::Retained { bytes, limit_bytes } => json!({
            "status": "retained",
            "bytes": bytes,
            "limit_bytes": limit_bytes,
        }),
        ScoutRetentionOutcome::Disabled => json!({
            "status": "disabled",
        }),
        ScoutRetentionOutcome::FallbackToLive {
            cut,
            bytes,
            limit_bytes,
        } => json!({
            "status": "fallback_to_live",
            "cut": cut,
            "bytes": bytes,
            "limit_bytes": limit_bytes,
        }),
    }
}

#[cfg(any(feature = "cuda", test))]
fn write_warm_chunk_artifacts(
    output: Option<&PinnedOutputDir>,
    index: usize,
    wire: &BlockChunkWire<'_>,
) -> PipelineResult<()> {
    let Some(dir) = output else {
        return Ok(());
    };
    dir.write_exclusive(&format!("chunk-{index}.bin"), wire.proof)?;
    if let Some(certificate) = wire.certificate {
        dir.write_exclusive(&format!("chunk-{index}.cert"), certificate)?;
    }
    Ok(())
}

fn write_chunk_artifacts(
    output: Option<&Path>,
    index: usize,
    wire: &BlockChunkWire<'_>,
) -> PipelineResult<()> {
    let Some(dir) = output else {
        return Ok(());
    };
    fs::write(dir.join(format!("chunk-{index}.bin")), wire.proof)?;
    if let Some(certificate) = wire.certificate {
        fs::write(dir.join(format!("chunk-{index}.cert")), certificate)?;
    }
    Ok(())
}

fn flat_chunk_record(timing: BlockChunkTiming, parity: Option<(bool, Option<bool>)>) -> Value {
    let mut record = json!({
        "kind": "chunk",
        "chunk": timing.index,
        "last": timing.last,
        "stage_ms": {
            "seal": timing.prove.as_secs_f64() * 1e3,
            "certificate_wait": timing.certificate_wait.map(|d| d.as_secs_f64() * 1e3),
            "proof_wire": timing.wire.as_secs_f64() * 1e3,
            "verify_receipt": timing.verify.as_secs_f64() * 1e3,
            "certificate_wire": timing.certificate_wire.map(|d| d.as_secs_f64() * 1e3),
        },
        "verified": true,
    });
    if let Some((proof_equal, cert_equal)) = parity {
        record["proof_bytes_equal"] = json!(proof_equal);
        record["certificate_bytes_equal"] = json!(cert_equal);
    }
    record
}

struct BaselineChunk {
    proof: Box<[u8]>,
    certificate: Option<Box<[u8]>>,
}

fn cpu_baseline(
    request: ProgramRequest<'_>,
    admission: &Admission,
) -> PipelineResult<VecDeque<BaselineChunk>> {
    let mut chunks = VecDeque::new();
    request.prove_with_backend_wire(admission, &CpuBackend, |_, wire| {
        chunks.push_back(BaselineChunk {
            proof: wire.proof.into(),
            certificate: wire.certificate.map(Into::into),
        });
        Ok(())
    })?;
    Ok(chunks)
}

fn compare_parity(
    baseline: Option<&mut VecDeque<BaselineChunk>>,
    wire: &BlockChunkWire<'_>,
) -> PipelineResult<Option<(bool, Option<bool>)>> {
    let Some(baseline) = baseline else {
        return Ok(None);
    };
    let cpu = baseline.pop_front().ok_or("missing CPU baseline chunk")?;
    let proof_equal = wire.proof == cpu.proof.as_ref();
    let cert_equal = match (wire.certificate, cpu.certificate.as_deref()) {
        (None, None) => None,
        (observed, expected) => Some(observed == expected),
    };
    if !proof_equal || cert_equal == Some(false) {
        return Err("stream bytes differ from the canonical CPU baseline".into());
    }
    Ok(Some((proof_equal, cert_equal)))
}

fn open_marker_sink(path: &Path) -> PipelineResult<BufWriter<File>> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(BufWriter::new(File::create(path)?))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "runner integration and CLI checks")]
mod tests {
    use super::*;
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use tempfile::NamedTempFile;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    // keep: (b) guest setup failure precedes the thread report on either route
    #[test]
    fn guest_build_precedes_thread_report() -> PipelineResult<()> {
        let target = NamedTempFile::new()?;
        let guests = CensusGuestBuilder {
            target: target.path().to_owned(),
            build_runner: PathBuf::new(),
            llvm_objdump: PathBuf::new(),
        };
        let cli = ["prove_block", "--events", "log", "a", "b", "c", "d"];
        let mut args = Args::try_parse_from(cli)?;
        let events = Events::new(None);
        for cuda in [false, true] {
            args.cuda = cuda;
            let mut run = json!({});
            assert!(build_recursive_guest(&guests, 2, &args, &events, &mut run).is_err());
            assert!(run.get("threads").is_none());
        }
        Ok(())
    }

    // keep: (a) --warm-blocks parses repeated and semicolon-separated request specs cleanly
    #[test]
    fn parse_warm_blocks_specs_and_artifact_paths() -> PipelineResult<()> {
        let specs = parse_warm_blocks(&[
            "a.in,a.exp,out_a;b.in,b.exp".into(),
            "c.in,c.exp,out_c".into(),
        ])?;
        assert_eq!(
            specs,
            vec![
                WarmBlockSpec {
                    input: PathBuf::from("a.in"),
                    expected: PathBuf::from("a.exp"),
                    output: Some(PathBuf::from("out_a")),
                },
                WarmBlockSpec {
                    input: PathBuf::from("b.in"),
                    expected: PathBuf::from("b.exp"),
                    output: None,
                },
                WarmBlockSpec {
                    input: PathBuf::from("c.in"),
                    expected: PathBuf::from("c.exp"),
                    output: Some(PathBuf::from("out_c")),
                },
            ]
        );
        assert!(parse_warm_blocks(&["only_input".into()]).is_err());
        assert_eq!(
            request_artifact_path(Path::new("/tmp/trace.json"), 1, 2),
            PathBuf::from("/tmp/trace-req-1.json")
        );
        assert_eq!(
            request_artifact_path(Path::new("/tmp/trace.json"), 0, 1),
            PathBuf::from("/tmp/trace.json")
        );
        Ok(())
    }

    // keep: (a) --warm-blocks rejects reused, overlapping, non-empty, or trace/input-aliasing destinations before writes
    #[test]
    fn validate_warm_blocks_rejects_reused_or_aliased_outputs() -> PipelineResult<()> {
        let dir = tempfile::tempdir()?;
        let elf = dir.path().join("guest.elf");
        let out_a = dir.path().join("out_a");
        let out_b = dir.path().join("out_b");
        fs::create_dir_all(&out_a)?;
        fs::create_dir_all(&out_b)?;
        let spec_a = WarmBlockSpec {
            input: dir.path().join("a.in"),
            expected: dir.path().join("a.exp"),
            output: Some(out_a.clone()),
        };
        let spec_b = WarmBlockSpec {
            input: dir.path().join("b.in"),
            expected: dir.path().join("b.exp"),
            output: Some(out_b.clone()),
        };
        // Missing reads must fail at preflight before reserving any trace destination.
        let preflight_trace = dir.path().join("should-not-exist.jsonl");
        let missing_check = reserve_warm_destinations(
            &[spec_a.clone(), spec_b.clone()],
            &elf,
            Some(&preflight_trace),
            None,
        );
        assert!(missing_check.is_err());
        assert!(!dir.path().join("should-not-exist-req-0.jsonl").exists());

        fs::write(&elf, b"elf")?;
        fs::write(&spec_a.input, b"a-in")?;
        fs::write(&spec_a.expected, b"a-exp")?;
        fs::write(&spec_b.input, b"b-in")?;
        fs::write(&spec_b.expected, b"b-exp")?;
        let dir_as_read = WarmBlockSpec {
            input: out_a.clone(),
            expected: spec_a.expected.clone(),
            output: None,
        };
        assert!(validate_warm_specs(&[dir_as_read], &elf, None, None).is_err());

        let _ = validate_warm_specs(&[spec_a.clone(), spec_b.clone()], &elf, None, None)?;
        assert!(validate_warm_specs(&[spec_a.clone(), spec_a.clone()], &elf, None, None).is_err());

        let aliased = WarmBlockSpec {
            input: out_a.join("chunk-0.bin"),
            expected: dir.path().join("b.exp"),
            output: Some(out_b.clone()),
        };
        assert!(validate_warm_specs(&[spec_a.clone(), aliased], &elf, None, None).is_err());

        // Markers or Perfetto trace paths must never collide with a later request's input/expected or each other.
        let marker_base = dir.path().join("trace.jsonl");
        let colliding_input = WarmBlockSpec {
            input: dir.path().join("trace-req-0.jsonl"),
            expected: dir.path().join("b.exp"),
            output: None,
        };
        let marker_collision = validate_warm_specs(
            &[spec_a.clone(), colliding_input],
            &elf,
            Some(&marker_base),
            None,
        );
        assert!(marker_collision.is_err());
        let trace_collision = validate_warm_specs(
            &[spec_a.clone(), spec_b.clone()],
            &elf,
            Some(&marker_base),
            Some(&marker_base),
        );
        assert!(trace_collision.is_err());

        // Existing trace leaves and hard links to another request's expected file must be rejected untouched.
        fs::write(&spec_b.expected, b"expected-b-bytes")?;
        let hard_linked = dir.path().join("hard-trace-req-0.json");
        fs::hard_link(&spec_b.expected, &hard_linked)?;
        let hard_base = dir.path().join("hard-trace.json");
        let hard_markers = reserve_warm_destinations(
            &[spec_a.clone(), spec_b.clone()],
            &elf,
            Some(&hard_base),
            None,
        );
        assert!(hard_markers.is_err());
        let hard_perfetto = reserve_warm_destinations(
            &[spec_a.clone(), spec_b.clone()],
            &elf,
            None,
            Some(&hard_base),
        );
        assert!(hard_perfetto.is_err());
        assert_eq!(fs::read(&spec_b.expected)?, b"expected-b-bytes");

        // Ambiguous `..` after an absent path component must be rejected.
        let ambiguous = dir.path().join("missing_dir/../trace.json");
        let ambiguous_check = validate_warm_specs(&[spec_a.clone()], &elf, Some(&ambiguous), None);
        assert!(ambiguous_check.is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let real_parent = dir.path().join("real_parent");
            fs::create_dir_all(&real_parent)?;
            let link_parent = dir.path().join("link_parent");
            symlink(&real_parent, &link_parent)?;
            let sym_a = WarmBlockSpec {
                input: dir.path().join("a.in"),
                expected: dir.path().join("a.exp"),
                output: Some(real_parent.join("absent")),
            };
            let sym_b = WarmBlockSpec {
                input: dir.path().join("b.in"),
                expected: dir.path().join("b.exp"),
                output: Some(link_parent.join("absent")),
            };
            assert!(validate_warm_specs(&[sym_a, sym_b], &elf, None, None).is_err());

            // Symlink followed by `..` must resolve through the symlink target, not textually.
            let x_dir = dir.path().join("x");
            let y_sub = dir.path().join("y").join("sub");
            fs::create_dir_all(&x_dir)?;
            fs::create_dir_all(&y_sub)?;
            let y_expected = dir.path().join("y").join("target.exp");
            fs::write(&y_expected, b"y-expected")?;
            let x_link = x_dir.join("link");
            symlink(&y_sub, &x_link)?;
            let traverse_spec = WarmBlockSpec {
                input: dir.path().join("a.in"),
                expected: y_expected.clone(),
                output: None,
            };
            let traverse_trace = x_link.join("..").join("target.exp");
            let traverse_check =
                reserve_warm_destinations(&[traverse_spec], &elf, Some(&traverse_trace), None);
            assert!(traverse_check.is_err());
            assert_eq!(fs::read(&y_expected)?, b"y-expected");

            // Dangling symlinks must be rejected rather than treated as absent destinations.
            let dangling = dir.path().join("dangling.json");
            symlink(dir.path().join("nowhere"), &dangling)?;
            let dangling_check =
                reserve_warm_destinations(&[spec_a.clone()], &elf, Some(&dangling), None);
            assert!(dangling_check.is_err());

            // Identity-based containment must catch bind-mounted aliases with distinct names.
            let root = FileIdentity(1, 1);
            let bind_dir = FileIdentity(1, 42);
            let bind_out = ResolvedPath {
                full: PathBuf::from("/a"),
                exists: true,
                ancestors: vec![root.clone(), bind_dir.clone()],
                missing_suffix: Vec::new(),
            };
            let bind_trace = ResolvedPath {
                full: PathBuf::from("/b/trace-req-0.json"),
                exists: false,
                ancestors: vec![root.clone(), bind_dir.clone()],
                missing_suffix: vec![OsString::from("trace-req-0.json")],
            };
            let bind_sub_a = ResolvedPath {
                full: PathBuf::from("/a/sub"),
                exists: false,
                ancestors: vec![root.clone(), bind_dir.clone()],
                missing_suffix: vec![OsString::from("sub")],
            };
            let bind_sub_trace = ResolvedPath {
                full: PathBuf::from("/b/sub/trace-req-0.json"),
                exists: false,
                ancestors: vec![root.clone(), bind_dir.clone()],
                missing_suffix: vec![OsString::from("sub"), OsString::from("trace-req-0.json")],
            };
            let bind_sibling = ResolvedPath {
                full: PathBuf::from("/b/other"),
                exists: false,
                ancestors: vec![root, bind_dir],
                missing_suffix: vec![OsString::from("other")],
            };
            assert!(resolved_overlaps(&bind_out, &bind_trace));
            assert!(resolved_overlaps(&bind_trace, &bind_out));
            assert!(resolved_overlaps(&bind_sub_a, &bind_sub_trace));
            assert!(!resolved_overlaps(&bind_sub_a, &bind_sibling));
        }

        // Fresh destinations reserve exclusively and write through pinned handles without overwriting.
        let fresh_markers = dir.path().join("fresh-markers.jsonl");
        let fresh_perfetto = dir.path().join("fresh-perfetto.json");
        let mut reserved = reserve_warm_destinations(
            &[spec_a.clone(), spec_b.clone()],
            &elf,
            Some(&fresh_markers),
            Some(&fresh_perfetto),
        )?;
        assert_eq!(reserved.requests.len(), 2);
        assert_eq!(read_pinned_file(reserved.elf)?, b"elf");
        let wire = BlockChunkWire {
            proof: b"proof-bytes",
            certificate: Some(b"cert-bytes"),
        };
        let out_a_dir = reserved.requests[0].output.as_ref();
        write_warm_chunk_artifacts(out_a_dir, 0, &wire)?;
        assert!(write_warm_chunk_artifacts(out_a_dir, 0, &wire).is_err());
        assert_eq!(fs::read(out_a.join("chunk-0.bin"))?, b"proof-bytes");
        assert_eq!(fs::read(out_a.join("chunk-0.cert"))?, b"cert-bytes");
        let mut marker_file = reserved.requests[0]
            .markers
            .take()
            .ok_or("missing reserved markers")?;
        writeln!(marker_file, "{{\"kind\":\"test\"}}")?;
        drop(marker_file);
        let (perfetto_path, perfetto_file) = reserved.requests[0]
            .perfetto
            .take()
            .ok_or("missing reserved perfetto")?;
        Profile::write_perfetto_profiles_to(perfetto_file, &[])?;
        assert!(perfetto_path.exists());
        let mut req_iter = reserved.requests.into_iter();
        let req_a = req_iter.next().ok_or("missing request 0")?;
        let req_b = req_iter.next().ok_or("missing request 1")?;
        assert_eq!(read_pinned_file(req_a.input)?, b"a-in");
        assert_eq!(read_pinned_file(req_a.expected)?, b"a-exp");
        assert_eq!(read_pinned_file(req_b.input)?, b"b-in");
        assert_eq!(read_pinned_file(req_b.expected)?, b"expected-b-bytes");

        // Cold FlatArgs still requires positional INPUT and EXPECTED at parse time.
        assert!(FlatArgs::try_parse_from(["--flat", "elf"]).is_err());

        fs::write(out_b.join("stale.bin"), b"stale")?;
        assert!(validate_warm_specs(&[spec_a, spec_b], &elf, None, None).is_err());
        Ok(())
    }

    // keep: (e) warm preflight pins read handles against post-reservation symlink retargeting
    #[cfg(unix)]
    #[test]
    fn warm_preflight_read_handles_resist_symlink_retarget() -> PipelineResult<()> {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir()?;
        let real_elf = dir.path().join("real.elf");
        let real_a_in = dir.path().join("real_a.in");
        let real_a_exp = dir.path().join("real_a.exp");
        let real_b_in = dir.path().join("real_b.in");
        let real_b_exp = dir.path().join("real_b.exp");
        fs::write(&real_elf, b"elf-original")?;
        fs::write(&real_a_in, b"a-in-original")?;
        fs::write(&real_a_exp, b"a-exp-original")?;
        fs::write(&real_b_in, b"b-in-original")?;
        fs::write(&real_b_exp, b"b-exp-original")?;

        let elf_link = dir.path().join("elf.link");
        let b_in_link = dir.path().join("b_in.link");
        let b_exp_link = dir.path().join("b_exp.link");
        symlink(&real_elf, &elf_link)?;
        symlink(&real_b_in, &b_in_link)?;
        symlink(&real_b_exp, &b_exp_link)?;

        let out_a = dir.path().join("out_a");
        let out_b = dir.path().join("out_b");
        let markers = dir.path().join("markers.jsonl");
        let perfetto = dir.path().join("trace.json");
        let spec_a = WarmBlockSpec {
            input: real_a_in,
            expected: real_a_exp,
            output: Some(out_a.clone()),
        };
        let spec_b = WarmBlockSpec {
            input: b_in_link.clone(),
            expected: b_exp_link.clone(),
            output: Some(out_b),
        };
        let mut reserved = reserve_warm_destinations(
            &[spec_a, spec_b],
            &elf_link,
            Some(&markers),
            Some(&perfetto),
        )?;
        let wire = BlockChunkWire {
            proof: b"a-proof-artifact",
            certificate: None,
        };
        write_warm_chunk_artifacts(reserved.requests[0].output.as_ref(), 0, &wire)?;
        let mut marker_a = reserved.requests[0]
            .markers
            .take()
            .ok_or("missing request A markers")?;
        writeln!(marker_a, "{{\"kind\":\"req_a\"}}")?;
        drop(marker_a);
        let (perfetto_a_path, perfetto_a_file) = reserved.requests[0]
            .perfetto
            .take()
            .ok_or("missing request A perfetto")?;
        Profile::write_perfetto_profiles_to(perfetto_a_file, &[])?;

        fs::remove_file(&elf_link)?;
        fs::remove_file(&b_in_link)?;
        fs::remove_file(&b_exp_link)?;
        symlink(&perfetto_a_path, &elf_link)?;
        symlink(out_a.join("chunk-0.bin"), &b_in_link)?;
        symlink(dir.path().join("markers-req-0.jsonl"), &b_exp_link)?;

        let req_b = reserved.requests.pop().ok_or("missing request B")?;
        assert_eq!(read_pinned_file(reserved.elf)?, b"elf-original");
        assert_eq!(read_pinned_file(req_b.input)?, b"b-in-original");
        assert_eq!(read_pinned_file(req_b.expected)?, b"b-exp-original");
        Ok(())
    }

    // keep: (b) preflight rejects regular-file stdout/stderr aliasing a warm read
    #[cfg(unix)]
    #[test]
    fn warm_preflight_rejects_stdout_append_to_expected_file() -> PipelineResult<()> {
        let dir = tempfile::tempdir()?;
        let elf = dir.path().join("guest.elf");
        let a_in = dir.path().join("a.in");
        let a_exp = dir.path().join("a.exp");
        let b_in = dir.path().join("b.in");
        let b_exp = dir.path().join("b.exp");
        fs::write(&elf, b"elf")?;
        fs::write(&a_in, b"a-in")?;
        fs::write(&a_exp, b"a-exp")?;
        fs::write(&b_in, b"b-in")?;
        fs::write(&b_exp, b"b-expected-original")?;

        let out_a = dir.path().join("out_a");
        let out_b = dir.path().join("out_b");
        let markers = dir.path().join("markers.jsonl");
        let perfetto = dir.path().join("trace.json");
        let spec_a = WarmBlockSpec {
            input: a_in,
            expected: a_exp,
            output: Some(out_a.clone()),
        };
        let spec_b = WarmBlockSpec {
            input: b_in.clone(),
            expected: b_exp.clone(),
            output: Some(out_b.clone()),
        };
        let separate_log = File::create(dir.path().join("separate.log"))?;
        let dev_null = File::open("/dev/null")?;
        let append_b_exp = OpenOptions::new().append(true).open(&b_exp)?;

        let plan = validate_warm_specs(
            &[spec_a.clone(), spec_b.clone()],
            &elf,
            Some(&markers),
            Some(&perfetto),
        )?;
        let streams = StdStreamIdentities::from_streams(&append_b_exp, &separate_log)?;
        let err = reserve_warm_plan(plan, &streams)
            .err()
            .ok_or("expected stdout append alias refusal")?;
        let msg = err.to_string();
        assert!(msg.contains("stdout"), "{msg}");
        assert!(msg.contains("request 1 expected"), "{msg}");
        assert!(!out_a.exists());
        assert!(!out_b.exists());
        assert!(!dir.path().join("markers-req-0.jsonl").exists());
        assert!(!dir.path().join("trace-req-0.json").exists());
        assert_eq!(fs::read(&b_exp)?, b"b-expected-original");

        let append_b_in = OpenOptions::new().append(true).open(&b_in)?;
        let plan = validate_warm_specs(
            &[spec_a.clone(), spec_b.clone()],
            &elf,
            Some(&markers),
            Some(&perfetto),
        )?;
        let streams = StdStreamIdentities::from_streams(&dev_null, &append_b_in)?;
        let err = reserve_warm_plan(plan, &streams)
            .err()
            .ok_or("expected stderr append alias refusal")?;
        let msg = err.to_string();
        assert!(msg.contains("stderr"), "{msg}");
        assert!(msg.contains("request 1 input"), "{msg}");
        assert!(!out_a.exists());
        assert!(!dir.path().join("markers-req-0.jsonl").exists());

        let plan = validate_warm_specs(&[spec_a, spec_b], &elf, Some(&markers), Some(&perfetto))?;
        let streams = StdStreamIdentities::from_streams(&separate_log, &dev_null)?;
        let reserved = reserve_warm_plan(plan, &streams)?;
        assert_eq!(reserved.requests.len(), 2);
        Ok(())
    }

    // keep: (e) preflight catches hard-linked stdout or stderr aliasing warm reads by inode
    #[cfg(unix)]
    #[test]
    fn warm_preflight_rejects_hard_linked_stdout_or_stderr() -> PipelineResult<()> {
        let dir = tempfile::tempdir()?;
        let elf = dir.path().join("guest.elf");
        let a_in = dir.path().join("a.in");
        let a_exp = dir.path().join("a.exp");
        let b_in = dir.path().join("b.in");
        let b_exp = dir.path().join("b.exp");
        fs::write(&elf, b"elf")?;
        fs::write(&a_in, b"a-in")?;
        fs::write(&a_exp, b"a-exp")?;
        fs::write(&b_in, b"b-in")?;
        fs::write(&b_exp, b"b-exp-bytes")?;

        let b_log_path = dir.path().join("b.log");
        let elf_log_path = dir.path().join("elf.log");
        fs::hard_link(&b_exp, &b_log_path)?;
        fs::hard_link(&elf, &elf_log_path)?;

        let out_a = dir.path().join("out_a");
        let markers = dir.path().join("markers.jsonl");
        let spec_a = WarmBlockSpec {
            input: a_in,
            expected: a_exp,
            output: Some(out_a.clone()),
        };
        let spec_b = WarmBlockSpec {
            input: b_in,
            expected: b_exp.clone(),
            output: None,
        };
        let other_log = File::create(dir.path().join("other.log"))?;
        let b_log = OpenOptions::new().append(true).open(&b_log_path)?;

        let plan = validate_warm_specs(
            &[spec_a.clone(), spec_b.clone()],
            &elf,
            Some(&markers),
            None,
        )?;
        let streams = StdStreamIdentities::from_streams(&b_log, &other_log)?;
        let err = reserve_warm_plan(plan, &streams)
            .err()
            .ok_or("expected hard-linked stdout refusal")?;
        let msg = err.to_string();
        assert!(msg.contains("stdout"), "{msg}");
        assert!(msg.contains("request 1 expected"), "{msg}");
        assert!(!out_a.exists());
        assert!(!dir.path().join("markers-req-0.jsonl").exists());
        assert_eq!(fs::read(&b_exp)?, b"b-exp-bytes");

        let elf_log = OpenOptions::new().append(true).open(&elf_log_path)?;
        let plan = validate_warm_specs(&[spec_a, spec_b], &elf, Some(&markers), None)?;
        let streams = StdStreamIdentities::from_streams(&other_log, &elf_log)?;
        let err = reserve_warm_plan(plan, &streams)
            .err()
            .ok_or("expected hard-linked stderr refusal")?;
        let msg = err.to_string();
        assert!(msg.contains("stderr"), "{msg}");
        assert!(msg.contains("ELF"), "{msg}");
        assert!(!out_a.exists());
        assert!(!dir.path().join("markers-req-0.jsonl").exists());
        Ok(())
    }

    // keep: (a) both explicit whole-block scouts remain selectable on the streaming default
    #[test]
    fn flat_release_cuda_scout_routes() -> PipelineResult<()> {
        let route = |flags: &[&str]| -> PipelineResult<CudaScout> {
            let cli = ["--flat", "--release", "--cuda", "elf", "input", "expected"];
            let args = FlatArgs::try_parse_from(cli.into_iter().chain(flags.iter().copied()))?;
            Ok(args.cuda_scout(args.configuration()?))
        };
        let retained = CudaScout::Whole(ScoutRetention::default());
        let two_pass = CudaScout::Whole(ScoutRetention::Disabled);
        assert_eq!(route(&[])?, CudaScout::Stream);
        assert_eq!(route(&["--retain-scout"])?, retained);
        assert_eq!(route(&["--no-retain-scout"])?, two_pass);
        assert_eq!(route(&["--no-retain-scout", "--retain-scout"])?, retained);
        assert_eq!(route(&["--retain-scout", "--no-retain-scout"])?, two_pass);
        assert_eq!(
            route(&["--retain-scout-max-bytes", "4096"])?,
            CudaScout::Whole(ScoutRetention::Bounded { max_bytes: 4096 })
        );
        assert_eq!(route(&["--log-t", "25"])?, retained);
        assert_eq!(route(&["--configuration-mask", "19"])?, retained);
        Ok(())
    }

    // keep: (a) prove_block --flat runs the shared continuation stream, join, parity, and runner marker emission
    #[test]
    fn prove_block_flat_mode_cli_framing_and_join_markers() -> PipelineResult<()> {
        assert!(expected_output_bytes(&[0; 71], 8).is_err());
        assert!(expected_output_bytes(&[0; 72], 4).is_err());
        assert_eq!(expected_output_bytes(&[7; 72], 8)?.len(), 80);

        let dir = tempfile::tempdir()?;
        let elf = dir.path().join("guest.elf");
        let input = dir.path().join("input.bin");
        let expected = dir.path().join("expected.bin");
        let out_dir = dir.path().join("out");
        let markers_path = dir.path().join("stage-timings.jsonl");
        let trace_path = dir.path().join("block.perfetto.json");
        fs::write(&input, [1_u8, 2, 3, 4])?;
        let expected_72 = [42_u64.to_le_bytes(); 9].concat();
        fs::write(&expected, &expected_72)?;

        let layout = MemoryLayout::try_new(&MemoryConfig {
            program_size: Some(0),
            ..ETHEREUM_BLOCK_MEMORY
        })?;
        let output_hi = u32::try_from(layout.output_start)?;
        let mut words = vec![output_hi | 0xb7, 0x02a0_0113];
        words.extend(
            (0_u32..72)
                .step_by(8)
                .map(|offset| ((offset >> 5) << 25) | ((offset & 31) << 7) | 0x0020_b023),
        );
        words.push(0x0400_b423); // sd x0, 72(x1)
        words.resize(70, 0x0000_0013); // nop to span 2 chunks at log_T = 6
        words.push(0x0000_305b); // jolt.success
        fs::write(&elf, build_elf64(&words, &[], StrtabOrder::GnuLd))?;

        let cli: Vec<OsString> = vec![
            "--flat".into(),
            "--log-t".into(),
            "6".into(),
            "--configuration-mask".into(),
            "19".into(),
            "--verify-parity".into(),
            "--perfetto".into(),
            trace_path.as_os_str().to_owned(),
            "--markers-out".into(),
            markers_path.as_os_str().to_owned(),
            elf.as_os_str().to_owned(),
            input.as_os_str().to_owned(),
            expected.as_os_str().to_owned(),
            out_dir.as_os_str().to_owned(),
        ];
        assert!(!FlatArgs::try_parse_from(&cli)?.retain_scout);
        let mut retained = cli.clone();
        retained.push("--retain-scout".into());
        assert!(FlatArgs::try_parse_from(&retained).is_err());
        retained.push("--cuda".into());
        assert!(FlatArgs::try_parse_from(&retained)?.retain_scout);
        assert_eq!(
            FlatArgs::try_parse_from(&retained)?.scout_retention(),
            ScoutRetention::default()
        );
        assert_eq!(
            FlatArgs::try_parse_from(&cli)?.scout_retention(),
            ScoutRetention::Disabled
        );
        let mut without_cuda = cli.clone();
        without_cuda.push("--no-retain-scout".into());
        assert!(FlatArgs::try_parse_from(&without_cuda).is_err());
        let mut cuda = cli.clone();
        cuda.push("--cuda".into());
        assert_eq!(
            FlatArgs::try_parse_from(&cuda)?.scout_retention(),
            ScoutRetention::default()
        );
        let mut disabled = cuda.clone();
        disabled.push("--no-retain-scout".into());
        assert_eq!(
            FlatArgs::try_parse_from(&disabled)?.scout_retention(),
            ScoutRetention::Disabled
        );
        let mut reenabled = disabled.clone();
        reenabled.push("--retain-scout".into());
        assert!(FlatArgs::try_parse_from(&reenabled)?.retain_scout);
        assert_eq!(
            FlatArgs::try_parse_from(&reenabled)?.scout_retention(),
            ScoutRetention::default()
        );
        let mut redisabled = reenabled.clone();
        redisabled.push("--no-retain-scout".into());
        assert_eq!(
            FlatArgs::try_parse_from(&redisabled)?.scout_retention(),
            ScoutRetention::Disabled
        );
        let mut bounded = cuda.clone();
        bounded.extend([
            OsString::from("--retain-scout-max-bytes"),
            OsString::from("4096"),
        ]);
        assert_eq!(
            FlatArgs::try_parse_from(&bounded)?.scout_retention(),
            ScoutRetention::Bounded { max_bytes: 4096 }
        );
        bounded.push("--no-retain-scout".into());
        assert!(FlatArgs::try_parse_from(&bounded).is_err());
        if !try_run_flat(&cli, Instant::now())? {
            return Err("expected --flat command".into());
        }

        let trace: Value = serde_json::from_slice(&fs::read(trace_path)?)?;
        let entries = trace["traceEvents"].as_array().unwrap();
        for (index, name) in ["continuation.block.pre.cli", "continuation.block.join"]
            .iter()
            .enumerate()
        {
            assert!(entries.iter().any(|e| e["name"] == *name
                && e["ph"] == "X"
                && e["args"]["profile_index"] == index));
        }
        assert!(out_dir.join("chunk-0.bin").exists());
        assert!(!out_dir.join("chunk-0.cert").exists());
        assert!(out_dir.join("chunk-1.bin").exists());
        assert!(out_dir.join("chunk-1.cert").exists());

        let rows: Vec<Value> = fs::read_to_string(&markers_path)?
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let ops: Vec<&str> = rows
            .iter()
            .filter(|r| r["kind"] == "exclusive_receipt")
            .map(|r| r["operation"].as_str().unwrap())
            .collect();
        assert_eq!(
            ops,
            vec![
                "continuation.seal",
                "continuation.certificate.wait",
                "continuation.block.publish.proof_wire",
                "continuation.block.publish.verify",
                "continuation.block.publish.certificate_wire",
                "continuation.seal",
                "continuation.certificate.wait",
                "continuation.block.publish.proof_wire",
                "continuation.block.publish.verify",
                "continuation.block.publish.certificate_wire",
                "continuation.block.join",
            ]
        );
        let summary = rows.last().unwrap();
        assert_eq!(summary["kind"], "exclusive_summary");
        assert_eq!(summary["chunks"], 2);
        assert_eq!(summary["seams"], 1);
        assert_eq!(summary["released"], true);
        assert_eq!(summary["verified"], true);
        Ok(())
    }

    // keep: (c) direct advice framing matches postcard::to_stdvec across varint boundaries
    #[test]
    fn framed_advice_reader_matches_postcard() -> PipelineResult<()> {
        let dir = tempfile::tempdir()?;
        for len in [0_usize, 1, 127, 128, 16_383, 16_384, 1 << 21] {
            let bytes: Vec<_> = std::iter::successors(Some(7_u8), |b| Some(b.wrapping_add(31)))
                .take(len)
                .collect();
            let path = dir.path().join(format!("in-{len}.bin"));
            fs::write(&path, &bytes)?;
            let expected = postcard::to_stdvec(&bytes)?;
            let actual = read_framed_advice(&path)?;
            assert_eq!(actual, expected, "len={len}");
        }
        Ok(())
    }

    // keep: (b) flat CLI input loaders drain all reader threads on foreground error and worker panic
    #[test]
    fn flat_input_loader_drains_readers_on_error_and_panic() {
        use std::{
            panic::{catch_unwind, AssertUnwindSafe},
            sync::atomic::{AtomicUsize, Ordering},
        };

        let seen = AtomicUsize::new(0);
        let mixed = catch_unwind(AssertUnwindSafe(|| {
            load_flat_inputs(
                || {
                    let count = seen.fetch_add(1, Ordering::AcqRel);
                    assert_eq!(count, usize::MAX, "injected ELF reader panic");
                    Ok(Vec::new())
                },
                || {
                    let _ = seen.fetch_add(1, Ordering::AcqRel);
                    Err("injected advice failure".to_owned())
                },
                || {
                    let _ = seen.fetch_add(1, Ordering::AcqRel);
                    Ok(Vec::new())
                },
                || -> PipelineResult<()> { Err("injected foreground failure".into()) },
            )
        }))
        .unwrap();
        assert_eq!(seen.load(Ordering::Acquire), 3);
        assert!(mixed.is_err());

        let seen_both = AtomicUsize::new(0);
        let both = catch_unwind(AssertUnwindSafe(|| {
            load_flat_inputs(
                || {
                    let count = seen_both.fetch_add(1, Ordering::AcqRel);
                    assert_eq!(count, usize::MAX, "injected ELF panic");
                    Ok(Vec::new())
                },
                || {
                    let count = seen_both.fetch_add(1, Ordering::AcqRel);
                    assert_eq!(count, usize::MAX, "injected advice panic");
                    Ok(Vec::new())
                },
                || {
                    let _ = seen_both.fetch_add(1, Ordering::AcqRel);
                    Ok(Vec::new())
                },
                || -> PipelineResult<()> { Ok(()) },
            )
        }))
        .unwrap();
        assert_eq!(seen_both.load(Ordering::Acquire), 3);
        assert!(both.is_err());
    }

    // keep: (a) flat CLI compiler warmup panic is returned as an error instead of discarded
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[test]
    #[expect(clippy::panic, reason = "test injects compiler warmup worker panic")]
    fn flat_compiler_warmup_panic_returns_error() {
        let error = run_with_compiler_warmup(
            true,
            |_| panic!("injected compiler warmup panic"),
            || Ok(()),
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "native compiler warmup thread panicked");

        let combined = run_with_compiler_warmup(
            true,
            |_| panic!("injected compiler warmup panic"),
            || -> PipelineResult<()> { Err("input read failed".into()) },
        )
        .unwrap_err();
        assert_eq!(
            combined.to_string(),
            "input read failed; native compiler warmup thread panicked"
        );

        let skipped = run_with_compiler_warmup(
            false,
            |_| panic!("disabled warmup must not run"),
            || Ok(7_usize),
        )
        .unwrap();
        assert_eq!(skipped, 7);
    }
}
