//! Prove any ELF in continuation chunks, aggregate the chunks by recursion and
//! verify the root again on one thread. Admission matches `prove_block --row
//! benchmark`: the chunks use the release descriptor checks with the continuation
//! opt-in, and the Node row uses the release policy. A Node refuses chunk children
//! admitted under the release policy itself, because certified continuation profiles
//! cover only flat verification.
//!
//! The advised recursion stream needs a nonempty untrusted-advice region. The
//! default layout (32-byte input and output, 128-byte advice) keeps the input of
//! the `benches/guests/continuations` programs at `0x7fff_ff80`, and the driver
//! supplies one zero word of advice that those programs never read.
//!
//! The summary splits the wall time into chunk proving (`chunk_seconds`, from the
//! Node key load to the base stream release), the flat verification of every chunk
//! and seam that the stream runs before recursion (`flat_verify_seconds`), and Node
//! proving (`recursion_seconds`, from Node dispatch to the root). The short
//! teardowns between them count only towards `total_seconds`.

#![expect(
    clippy::print_stdout,
    reason = "the benchmark runner emits structured JSON records"
)]

#[path = "shared/run_scope.rs"]
mod run_scope;

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    fs,
    num::NonZeroUsize,
    path::PathBuf,
    rc::Rc,
    sync::OnceLock,
    time::Instant,
};

use binary_jolt_arith::{Addon, Configuration, LOG_T_MAX};
use binary_jolt_recursion::pin_host_allocator;
use binary_jolt_recursion::{
    guest::{CensusGuestBuilder, GuestImage},
    prove_program_with_node_prover,
    provenance::sha256,
    verify_root, ChunkSource, CpuNodeProver, HostNode, NodeGuest, NodeImage, NodeProof, NodeProver,
    NodeResult, PipelineResult, PreparedNode, ProgramRequest, ProofEvent, RecursionPolicy,
    RootVerification, SerializedNodeProof,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::{
            rows::{self, RV64IM_ZICCLSM_XKECCAK},
            RegistrationDescriptor,
        },
        Admission, DescriptorPolicy,
    },
    join::{group::NodeKind, union::ChildKind},
};
use clap::Parser;
use common::jolt_device::MemoryConfig;
use rayon::{current_num_threads, ThreadPoolBuilder};
use run_scope::{check_run, policy_name};
use serde_json::{json, Value};
use tracing::{
    dispatcher::{set_global_default, Dispatch},
    span::{Attributes, Id, Record},
    Event, Metadata, Subscriber,
};

#[derive(Parser)]
#[command(
    about = "Prove an ELF in continuation chunks, aggregate them by recursion and verify the root",
    override_usage = "prove_program [OPTIONS] --threads N --expected-words W,... ELF TARGET BUILD_RUNNER LLVM_OBJDUMP"
)]
struct Args {
    /// Rayon workers for proving.
    #[arg(long)]
    threads: NonZeroUsize,
    #[arg(long, default_value_t = 26, value_parser = clap::value_parser!(u8).range(1..=i64::from(LOG_T_MAX)))]
    log_t: u8,
    #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u32).range(2..=256))]
    chunk_cap: u32,
    /// Defaults to prove_block's benchmark configuration, RV64IM+Zicclsm+Xkeccak+Xbigint
    /// (mask 51). The benchmark row also admits mask 19, the same configuration without
    /// Xbigint.
    #[arg(long)]
    configuration_mask: Option<u16>,
    /// Public input as comma-separated little-endian u64 words.
    #[arg(long, value_delimiter = ',', conflicts_with = "input")]
    input_words: Vec<u64>,
    /// Public input bytes.
    #[arg(long)]
    input: Option<PathBuf>,
    /// Expected output as comma-separated little-endian u64 words.
    #[arg(
        long,
        value_delimiter = ',',
        required_unless_present = "expected",
        conflicts_with = "expected"
    )]
    expected_words: Vec<u64>,
    /// Expected output bytes.
    #[arg(long)]
    expected: Option<PathBuf>,
    /// Untrusted advice bytes; one zero word by default.
    #[arg(long)]
    advice: Option<PathBuf>,
    #[arg(long, default_value_t = 32)]
    max_input: u64,
    #[arg(long, default_value_t = 32)]
    max_output: u64,
    #[arg(long, default_value_t = 128)]
    max_advice: u64,
    #[arg(long, default_value_t = 64 << 10)]
    stack: u64,
    #[arg(long, default_value_t = 8 << 20)]
    heap: u64,
    /// One-thread root verifications; the summary reports their median.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    verify_repeats: u32,
    /// Directory for the root frame.
    #[arg(long)]
    output: Option<PathBuf>,
    elf: PathBuf,
    /// Cargo target directory for the Node guest build.
    target: PathBuf,
    build_runner: PathBuf,
    llvm_objdump: PathBuf,
}

fn words_or_file(words: &[u64], file: Option<&PathBuf>) -> PipelineResult<Vec<u8>> {
    match file {
        Some(path) => Ok(fs::read(path)?),
        None => Ok(words.iter().flat_map(|word| word.to_le_bytes()).collect()),
    }
}

/// The CPU Node prover, recording when the Node key is ready.
struct TimedNodes(Rc<Cell<Option<Instant>>>);

impl NodeProver for TimedNodes {
    type Image = HostNode;
    type Request = PreparedNode;
    type Proof = SerializedNodeProof;

    fn load(
        &mut self,
        image: GuestImage,
        kind: NodeKind,
        descriptor: RegistrationDescriptor,
        key: Option<&[u8]>,
    ) -> PipelineResult<NodeImage<HostNode>> {
        let image = CpuNodeProver.load(image, kind, descriptor, key)?;
        self.0.set(Some(Instant::now()));
        Ok(image)
    }

    fn prepare(image: &HostNode, public: &[u8], advice: &[u8]) -> NodeResult<PreparedNode> {
        CpuNodeProver::prepare(image, public, advice)
    }

    fn dispatch(
        &mut self,
        image: &HostNode,
        request: PreparedNode,
    ) -> NodeResult<SerializedNodeProof> {
        CpuNodeProver.dispatch(image, request)
    }

    fn verify(image: &HostNode, proof: SerializedNodeProof) -> NodeResult<NodeProof> {
        CpuNodeProver::verify(image, proof)
    }

    fn expanded_rows(request: &PreparedNode) -> Option<usize> {
        CpuNodeProver::expanded_rows(request)
    }

    fn proof_bytes(proof: &SerializedNodeProof) -> Option<usize> {
        CpuNodeProver::proof_bytes(proof)
    }
}

#[derive(Default)]
struct Level {
    nodes: usize,
    failed: usize,
    seconds: f64,
}

#[derive(Default)]
struct Observed {
    cycles: u64,
    chunks: Vec<Value>,
    prove_seconds: f64,
    released: Option<Instant>,
    last_node: Option<Instant>,
    /// Tree level of each proved interval; base groups are level 1.
    levels: BTreeMap<[usize; 2], usize>,
    per_level: BTreeMap<usize, Level>,
}

const JOIN_SPAN: &str = "continuation.block.join";
const NODES_SPAN: &str = "recursion.nodes";
static JOIN_START: OnceLock<Instant> = OnceLock::new();
static JOIN_END: OnceLock<Instant> = OnceLock::new();
static NODES_START: OnceLock<Instant> = OnceLock::new();

/// Records when the flat join and Node dispatch run. Every other span and event
/// stays disabled.
struct PhaseClock;

impl Subscriber for PhaseClock {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.is_span() && [JOIN_SPAN, NODES_SPAN].contains(&metadata.name())
    }

    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let join = span.metadata().name() == JOIN_SPAN;
        Id::from_u64(if join { 1 } else { 2 })
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, _: &Event<'_>) {}

    fn enter(&self, span: &Id) {
        let start = match span.into_u64() {
            1 => &JOIN_START,
            _ => &NODES_START,
        };
        let _ = start.set(Instant::now());
    }

    fn exit(&self, span: &Id) {
        if span.into_u64() == 1 {
            let _ = JOIN_END.set(Instant::now());
        }
    }
}

#[cfg(unix)]
fn peak_rss_bytes() -> PipelineResult<Option<u64>> {
    use std::{io::Error, mem::MaybeUninit};

    use libc::{rusage, RUSAGE_SELF};

    let mut usage = MaybeUninit::<rusage>::uninit();
    // SAFETY: getrusage initializes the pointed-to rusage on success.
    if unsafe { libc::getrusage(RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return Err(Error::last_os_error().into());
    }
    // SAFETY: the successful call initialized every field of usage.
    let maximum = u64::try_from(unsafe { usage.assume_init() }.ru_maxrss)?;
    let bytes_per_unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
    Ok(Some(maximum * bytes_per_unit))
}

#[cfg(not(unix))]
fn peak_rss_bytes() -> PipelineResult<Option<u64>> {
    Ok(None)
}

fn main() -> PipelineResult<()> {
    // SAFETY: first statement of `main` in a standalone binary with no
    // library-constructor threads, before initializing Rayon or spawning threads.
    let _ = unsafe { pin_host_allocator() };
    let args = Args::parse();
    set_global_default(Dispatch::new(PhaseClock))
        .map_err(|_| "a tracing subscriber is already installed")?;
    // Deep Rayon frames have overflowed the 2 MiB default in long runs.
    ThreadPoolBuilder::new()
        .num_threads(args.threads.get())
        .stack_size(64 << 20)
        .build_global()?;
    let configuration = match args.configuration_mask {
        Some(mask) => Configuration::from_mask(mask).ok_or("invalid --configuration-mask")?,
        None => RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint),
    };
    let row = rows::continuation_advice_benchmark(configuration)?;
    let policy = DescriptorPolicy::with_continuations(args.chunk_cap);
    let descriptor = row.encode();
    let admission = Admission::admit(policy, &descriptor)?;
    let node_row = check_run(
        &admission,
        &row.digest(),
        policy,
        configuration,
        args.log_t,
        args.chunk_cap,
    )?;

    let program = fs::read(&args.elf)?;
    let elf_sha256 = sha256(&program);
    let public_input = words_or_file(&args.input_words, args.input.as_ref())?;
    let expected_output = words_or_file(&args.expected_words, args.expected.as_ref())?;
    let advice = match &args.advice {
        Some(path) => fs::read(path)?,
        None => vec![0; 8],
    };
    let request = ProgramRequest {
        program,
        public_input,
        advice: &advice,
        chunk_cap: args.chunk_cap,
        expected_output,
        memory: MemoryConfig {
            max_input_size: args.max_input,
            max_output_size: args.max_output,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: args.max_advice,
            stack_size: args.stack,
            heap_size: args.heap,
            program_size: None,
        },
        configuration,
        log_T: args.log_t,
        ram: Default::default(),
        replay_cuts: None,
    };

    let started = Instant::now();
    let guests = CensusGuestBuilder {
        target: args.target.clone(),
        build_runner: args.build_runner.clone(),
        llvm_objdump: args.llvm_objdump.clone(),
    };
    let mut node_guest = Some(guests.build_capped(args.chunk_cap)?);
    let guest_seconds = started.elapsed().as_secs_f64();

    let loaded = Rc::new(Cell::new(None));
    let observed = RefCell::new(Observed::default());
    let started = Instant::now();
    let proved = prove_program_with_node_prover(
        ChunkSource::Stream(request),
        &admission,
        &node_row,
        NodeGuest::Build(&mut || {
            node_guest
                .take()
                .ok_or_else(|| "the Node guest was already loaded".into())
        }),
        TimedNodes(Rc::clone(&loaded)),
        |event| {
            let mut observed = observed.borrow_mut();
            match event {
                ProofEvent::Chunk {
                    index,
                    proof,
                    cut,
                    prove_seconds,
                    verify_seconds,
                    ..
                } => {
                    let record = json!({
                        "kind": "chunk", "index": index, "end_cycle": cut.end_cycle,
                        "cycles": cut.end_cycle - observed.cycles, "proof_bytes": proof.len(),
                        "prove_seconds": prove_seconds, "verify_seconds": verify_seconds,
                        "elapsed_seconds": started.elapsed().as_secs_f64(),
                    });
                    println!("{record}");
                    observed.cycles = cut.end_cycle;
                    observed.prove_seconds += prove_seconds;
                    observed.chunks.push(record);
                }
                ProofEvent::BaseStreamReleased => observed.released = Some(Instant::now()),
                ProofEvent::NodeAttempt(attempt) => {
                    let kind = attempt.group.map(|group| group.kind());
                    let size = attempt.group.map_or(0, |group| group.get());
                    let level = match kind {
                        Some(ChildKind::Base) => Some(1),
                        Some(ChildKind::Recursive) => attempt.child_intervals[..size]
                            .iter()
                            .map(|child| observed.levels.get(child).copied())
                            .try_fold(0, |top, level| Some(top.max(level?)))
                            .map(|top| top + 1),
                        None => None,
                    };
                    let interval = [attempt.interval.start, attempt.interval.end];
                    let ok = attempt.failed_phase.is_none();
                    if let Some(level) = level {
                        if ok {
                            let _ = observed.levels.insert(interval, level);
                        }
                        let entry = observed.per_level.entry(level).or_default();
                        entry.nodes += usize::from(ok);
                        entry.failed += usize::from(!ok);
                        entry.seconds += attempt.elapsed_seconds;
                    }
                    println!(
                        "{}",
                        json!({
                            "kind": "node", "interval": interval, "level": level,
                            "children": size, "verified": ok,
                            "failed_phase": attempt.failed_phase, "error": attempt.error,
                            "expanded_rows": attempt.expanded_rows,
                            "rows_lower_bound": attempt.rows_lower_bound,
                            "proof_bytes": attempt.proof_bytes, "frame_bytes": attempt.frame_bytes,
                            "prove_seconds": attempt.prove_seconds,
                            "verify_seconds": attempt.verify_seconds,
                            "attempt_seconds": attempt.elapsed_seconds,
                            "elapsed_seconds": started.elapsed().as_secs_f64(),
                        })
                    );
                }
                ProofEvent::Node { .. } => observed.last_node = Some(Instant::now()),
                ProofEvent::RootVerified { .. } => {}
            }
            Ok(())
        },
    )?;
    let total = started.elapsed();
    let observed = observed.into_inner();
    let loaded = loaded.get().ok_or("the Node image was never loaded")?;
    let released = observed
        .released
        .ok_or("the base stream was never released")?;
    let last_node = observed.last_node.ok_or("no Node was proved")?;
    let (Some(join_start), Some(join_end), Some(nodes_start)) =
        (JOIN_START.get(), JOIN_END.get(), NODES_START.get())
    else {
        return Err("the flat join or Node dispatch span never ran".into());
    };

    let first = proved.chunks.first().ok_or("the proof has no chunks")?;
    let verification = RootVerification {
        chunk_context: first.context(),
        chunk_request: first.request(),
        base_descriptor: &descriptor,
        node_key: &proved.node_key,
        pin: &proved.base_pin,
    };
    let single = ThreadPoolBuilder::new().num_threads(1).build()?;
    let mut verify_seconds = Vec::new();
    for _ in 0..args.verify_repeats {
        let started = Instant::now();
        let verified = single.install(|| {
            verify_root(
                &verification,
                &proved.root.frame,
                policy.continuation,
                RecursionPolicy::Experimental,
            )
        })?;
        verify_seconds.push(started.elapsed().as_secs_f64());
        if verified.chunk_count as usize != proved.chunks.len() {
            return Err("the root covers a different chunk count".into());
        }
    }
    verify_seconds.sort_by(f64::total_cmp);
    let median = verify_seconds[(verify_seconds.len() - 1) / 2]
        .midpoint(verify_seconds[verify_seconds.len() / 2]);
    if let Some(directory) = &args.output {
        fs::create_dir_all(directory)?;
        fs::write(directory.join("root.frame"), &proved.root.frame)?;
    }

    let levels: Vec<Value> = observed
        .per_level
        .iter()
        .map(|(level, entry)| {
            json!({
                "level": level, "nodes": entry.nodes, "failed_attempts": entry.failed,
                "seconds": entry.seconds,
            })
        })
        .collect();
    println!(
        "{}",
        json!({
            "kind": "summary", "root_verified": true,
            "elf_sha256": elf_sha256, "configuration_mask": configuration.mask(),
            "log_t": args.log_t, "chunk_cap": args.chunk_cap, "threads": current_num_threads(),
            "chunk_admission": policy_name(policy), "node_admission": "release",
            "cycles": observed.cycles, "chunks": proved.chunks.len(),
            "node_guest_build_seconds": guest_seconds,
            "node_load_seconds": loaded.duration_since(started).as_secs_f64(),
            "chunk_seconds": released.duration_since(loaded).as_secs_f64(),
            "chunk_prove_seconds_sum": observed.prove_seconds,
            "flat_verify_seconds": join_end.duration_since(*join_start).as_secs_f64(),
            "recursion_seconds": last_node.duration_since(*nodes_start).as_secs_f64(),
            "levels": levels,
            "total_seconds": total.as_secs_f64(),
            "peak_rss_bytes": peak_rss_bytes()?,
            "root_frame_bytes": proved.root.frame.len(),
            "root_expanded_rows": proved.root.expanded_rows,
            "root_verify_seconds_1_thread": median,
            "root_verify_seconds_1_thread_all": verify_seconds,
        })
    );
    Ok(())
}
