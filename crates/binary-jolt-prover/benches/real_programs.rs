//! Trace-to-proof phase benchmark. Setup, diagnostic trace statistics, verification and
//! destruction are excluded; `phase_sum` adds the measured phases rather than
//! reporting whole-process wall time. Proofs use the production WHIR commitment.
//! The witness comes from chunked `trace_adapt`, timed as `trace_adapt_total`;
//! `trace_adapt_pipeline_total` sums it, construct and prove_total. The standalone
//! `trace` and `admit_adapt` phases run first and their outputs are dropped, so
//! `trace_adapt` runs on warm caches; `pipeline_total` and `phase_sum` keep their
//! historical phases and exclude `trace_adapt_total`. `trace_peak_bytes`,
//! `admit_adapt_peak_bytes` and `trace_adapt_peak_bytes` are requested-byte peaks
//! above each phase's starting live bytes; `peak_requested_bytes` is the absolute
//! peak of the whole sample. A reallocation counts only its size change, so
//! `trace_adapt_peak_bytes` misses the transient in which fact growth holds the old
//! and new buffers at once. `construct_prove_peak_bytes` is the peak above the live
//! bytes at the start of witness construction, through the end of proving. With `--trace-statistics`, `trace_peak_bytes` includes the
//! sets used to collect trace statistics.
//! `real_programs/btreemap --iterations 16 --decode-mode data-holes` uses the
//! unchanged SDK guest, whose unexecuted runtime text prevents strict decoding.
//! `--trace-statistics` prints aggregate trace structure after proving; member and round
//! hook timings are enabled with `--details`. That flag also installs a tracing
//! subscriber and prints inclusive `span.rv64i.*` / `span.mext.*` wall totals and
//! `span_counts` per sample. `span_live_bytes` contains [entry, exit] process-wide
//! live requested bytes per entered interval, including concurrent work; these are
//! retained-byte diagnostics, not component peaks. Component totals overlap their containing stages;
//! `layout_summary` reports checked sheet geometry, family capacities and address
//! widths. `read_path_groups` reports observed bank groups and per-column read
//! counts from the reduction's setup spans; it does not identify individual reads.
//! Use runs without `--details` for latency comparisons.
//! Each positional `real_programs/<guest>[@<configuration>]` names one cell, proved
//! under the configuration's `Display` name (default `rv64i`); several cells
//! alternate sample by sample. `straddle-loop`, `aligned-loop` and `byte-loop` are
//! the generated access loops of `support/access_loop.rs`, run `--iterations` times;
//! `input-loop` and `recursion` take `--iterations` as their input.
//! `--pad-words <n>` moves a position-independent guest's text past a jump over at
//! least `n` unreachable no-ops, so configurations can be compared at one bytecode
//! size; the guest's own output check catches a guest that is not.
//! `--elf <path>` replaces the selected guest's ELF, retaining its input and
//! output check for instruction-cost experiments on the same workload.
//! `--binary-digests` proves and verifies the shared binary-multiply fixture
//! under its six configurations without Zicclsm or Keccak, printing wire hashes.
//! It uses the chunked tracer directly; the standalone RV64IM tracer cannot
//! decode these extensions.
//! `--chrome-trace <path>` records one proving sample on separate worker tracks.
//! It requires one cell, thread count, iteration count and sample, and conflicts
//! with `--details` and `--prepare-only`. Warm up separately.
//! For an M cell, `--bitz` selects the configuration's committed benchmark descriptor.
//! The descriptor must be in the named benchmark catalogue.
//! `--prove-cpu` prints the process CPU time for proving without enabling tracing.
//! Configurations without M retain the ordinary proof path. Integer proving has no phase
//! observer, so its native batch wall fields are absent; hook and trace spans remain.

#[path = "support/access_loop.rs"]
mod access_loop;
#[expect(dead_code, reason = "the access loop uses a subset of the encodings")]
#[cfg(not(test))]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[cfg(test)]
use witness::asm;
#[expect(
    dead_code,
    clippy::unwrap_used,
    reason = "the digest command uses the test fixture's setup and only part of its helpers"
)]
#[path = "../tests/support/binary_multiply.rs"]
mod binary_multiply;
#[path = "support/chrome_trace.rs"]
mod chrome_trace;
#[path = "support/ethblock/mod.rs"]
mod ethblock;
#[path = "support/ethblock/config.rs"]
mod ethblock_config;
#[path = "support/m/guests.rs"]
mod m_guests;
#[path = "support/prepared_context.rs"]
mod prepared_context;
#[path = "support/profile/keccak.rs"]
mod profile_keccak;
#[path = "support/profile/memory.rs"]
mod profile_memory;
#[path = "support/real/commitment.rs"]
mod real_commitment;
#[path = "support/real/components.rs"]
mod real_components;
#[path = "support/real/layout.rs"]
mod real_layout;
#[path = "support/real/profile.rs"]
mod real_profile;
#[expect(
    dead_code,
    reason = "the benchmark uses observed preparation instead of the corpus convenience methods"
)]
#[path = "../tests/support/real_programs.rs"]
mod real_programs;
#[cfg(test)]
#[path = "../tests/support/segment_replay.rs"]
mod segment_replay;
#[path = "../tests/support/standard_programs.rs"]
mod standard_programs;
#[cfg(test)]
#[expect(dead_code, reason = "the shared timing test uses the narrow fixture")]
#[path = "support/witness.rs"]
mod witness;

use access_loop::Access;
use binary_jolt_arith::{bytecode::Mode, Configuration};
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
use binary_jolt_prover::{
    backend::BinaryJoltBackend, commitment::BitsCommitmentProver, family, key::ProgramKeyError,
    plane::WitnessTraceRef, prover::prove,
};
use binary_jolt_verifier::admission::DescriptorPolicy;

use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, ContinuationScope, DomainError, RegistrationDescriptor},
        Admission,
    },
    key::KeyError,
    program::ProgramMode,
    proof::{inspect, inspect_checked, stream::ProofReads},
    verifier::{verify, ByteAdmission, VerifyRequest},
    whir::WhirBits,
};
use chrome_trace::{cpu_time, TraceCpu};
use common::jolt_device::MemoryConfig;
use jolt_riscv::RamAccess;
use libc::CLOCK_PROCESS_CPUTIME_ID;
use m_guests::NAMES;
use profile_memory::ProfileMemory;
use rayon::ThreadPoolBuilder;
use real_commitment::{Clock, Timed};
use real_components::ComponentTiming;
use real_profile::{trace_statistics, AllocationMeasurement, Driver, Reporter, TraceStatistics};
use real_programs::{Guest, PreparationEvent, GUESTS};
use serde_json::Value;
use sha3::{Digest, Sha3_256};
use standard_programs::{StandardGuest, STANDARD_GUESTS};
use std::{
    collections::{BTreeMap, HashSet},
    error::Error,
    fmt::Write as _,
    fs::File,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
use tracing_chrome::ChromeLayerBuilder;
use tracing_subscriber::{layer::SubscriberExt, registry::Registry};

type BenchError = Box<dyn Error + Send + Sync>;

/// A guest by its index in `GUESTS` or `STANDARD_GUESTS`, or a generated loop.
enum Source {
    Bare(usize),
    Standard(usize),
    Loop(Access),
    MGuest(usize),
    KeccakMix,
}

/// One guest proved under one configuration.
struct Cell {
    guest: String,
    source: Source,
    configuration: Configuration,
}

/// An ELF, its memory configuration and input, and the expected public output.
struct Run {
    elf: Vec<u8>,
    config: MemoryConfig,
    input: Vec<u8>,
    output: Option<Vec<u8>>,
}

impl Cell {
    /// Parses `real_programs/<guest>` with an optional `@<configuration>` suffix
    /// naming a configuration by its `Display` form.
    fn parse(arg: &str) -> Result<Self, BenchError> {
        let cell = arg
            .strip_prefix("real_programs/")
            .ok_or("expected real_programs/<guest>[@<configuration>]")?;
        let (guest, configuration) = match cell.split_once('@') {
            Some((guest, name)) => (
                guest,
                Configuration::ALL
                    .into_iter()
                    .find(|configuration| configuration.to_string() == name)
                    .ok_or("unknown configuration")?,
            ),
            None => (cell, Configuration::RV64I),
        };
        let source = if guest == "m-keccak-mix" {
            Source::KeccakMix
        } else if let Some(access) = Access::named(guest) {
            Source::Loop(access)
        } else if let Some(index) = GUESTS.iter().position(|real| real.name == guest) {
            Source::Bare(index)
        } else if let Some(index) = NAMES.iter().position(|name| *name == guest) {
            Source::MGuest(index)
        } else {
            Source::Standard(
                STANDARD_GUESTS
                    .iter()
                    .position(|standard| standard.name == guest)
                    .ok_or("unknown real guest")?,
            )
        };
        Ok(Self {
            guest: guest.into(),
            source,
            configuration,
        })
    }

    fn context(&self) -> String {
        format!(
            "real_programs/{} configuration={}",
            self.guest, self.configuration
        )
    }

    /// `input-loop` sums the first `count` integers and `recursion` recurses `count`
    /// deep; `byte-checksum` has a fixed workload. The bare guests' linker script
    /// places a 4 KiB stack below the image, which bounds the recursion depth.
    fn run(&self, count: u32) -> Result<Run, BenchError> {
        match self.source {
            Source::KeccakMix => profile_keccak::run(count),
            Source::MGuest(index) => m_guests::run(index, count),
            Source::Bare(index) => {
                let guest: &Guest = &GUESTS[index];
                let n = u64::from(count);
                let (input, output) = match guest.name {
                    "input-loop" => (n, n * n.saturating_sub(1) / 2),
                    "recursion" => (n, 1 + n * (n + 1) / 2),
                    _ => (guest.input, guest.output),
                };
                Ok(Run {
                    elf: guest.elf.to_vec(),
                    config: MemoryConfig {
                        max_input_size: 8,
                        max_output_size: 8,
                        max_trusted_advice_size: 0,
                        max_untrusted_advice_size: 0,
                        stack_size: 4096,
                        heap_size: 4096,
                        program_size: None,
                    },
                    input: input.to_le_bytes().to_vec(),
                    output: Some(output.to_le_bytes().to_vec()),
                })
            }
            Source::Standard(index) => {
                let guest: &StandardGuest = &STANDARD_GUESTS[index];
                Ok(Run {
                    elf: guest.elf.to_vec(),
                    config: guest.config(),
                    input: guest.input(count)?,
                    output: guest.expected_output(count)?,
                })
            }
            Source::Loop(access) => Ok(Run {
                elf: access.elf()?,
                config: Access::config(),
                input: Access::input(count),
                output: Some(access.output(count).to_vec()),
            }),
        }
    }
}

impl Run {
    /// `self` with its text, one loadable segment at `0x8000_0000`, moved past a
    /// jump over at least `words` no-ops. The text moves by a multiple of 16 bytes,
    /// which keeps a stack placed relative to it aligned.
    fn padded(self, words: usize) -> Result<Self, BenchError> {
        if words == 0 {
            return Ok(self);
        }
        // JAL reaches forward at most 2^20 - 2 bytes.
        let (skip, offset) = words
            .checked_add(1)
            .and_then(|count| count.checked_next_multiple_of(4))
            .and_then(|skip| {
                Some((
                    skip,
                    i32::try_from(skip.checked_mul(INSTRUCTION_BYTES as usize)?).ok()?,
                ))
            })
            .filter(|&(_, offset)| offset < 1 << 20)
            .ok_or_else(|| format!("--pad-words {words} exceeds the JAL range"))?;
        let mut text = vec![asm::jal(0, offset)];
        text.resize(skip, asm::addi(0, 0, 0));
        text.extend(text_words(&self.elf)?);
        Ok(Self {
            elf: build_elf64(&text, &[], StrtabOrder::GnuLd),
            ..self
        })
    }
}

/// The words of `elf`'s only loadable segment, which must start at the entry point
/// `0x8000_0000` and have no zero-filled tail.
fn text_words(elf: &[u8]) -> Result<Vec<u32>, BenchError> {
    let read = |offset: u64, width: usize| -> Result<u64, BenchError> {
        let start = usize::try_from(offset)?;
        let bytes = elf
            .get(start..start.checked_add(width).ok_or("truncated ELF")?)
            .ok_or("truncated ELF")?;
        Ok(bytes
            .iter()
            .rev()
            .fold(0, |value, &byte| value << 8 | u64::from(byte)))
    };
    let (entry, table, entry_size) = (read(24, 8)?, read(32, 8)?, read(54, 2)?);
    let mut loads = Vec::new();
    for index in 0..read(56, 2)? {
        let header = table + index * entry_size;
        if read(header, 4)? == 1 {
            loads.push(header);
        }
    }
    let [header] = loads[..] else {
        return Err("padding needs one loadable segment".into());
    };
    let (offset, address, size) = (
        read(header + 8, 8)?,
        read(header + 16, 8)?,
        read(header + 32, 8)?,
    );
    if entry != 0x8000_0000
        || address != entry
        || read(header + 40, 8)? != size
        || !size.is_multiple_of(INSTRUCTION_BYTES)
    {
        return Err("padding needs the text at 0x8000_0000 with no zero fill".into());
    }
    (0..size / INSTRUCTION_BYTES)
        .map(|word| Ok(u32::try_from(read(offset + INSTRUCTION_BYTES * word, 4)?)?))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BenchmarkOpening {
    Default,
    BitZ,
}

struct Options {
    cells: Vec<Cell>,
    threads: Vec<usize>,
    samples: usize,
    iterations: Vec<u32>,
    pad_words: usize,
    elf: Option<String>,
    decode: DecodeMode,
    prepare_only: bool,
    trace_statistics: bool,
    details: bool,
    chrome_trace: Option<String>,
    prove_cpu: bool,
    opening: BenchmarkOpening,
}

#[expect(
    non_snake_case,
    reason = "protocol dimensions follow mathematical notation"
)]
struct Sample {
    phases: BTreeMap<String, Duration>,
    cycles: usize,
    log_T: u8,
    log_K_bytecode: usize,
    unaligned_accesses: u64,
    slow_path_cycles: u64,
    padded: usize,
    bytecode: usize,
    ram: usize,
    ram_accesses: usize,
    mix: BTreeMap<String, usize>,
    family_records: Option<[usize; 2]>,
    domain: usize,
    trace_statistics: Option<TraceStatistics>,
    proof_bytes: Option<usize>,
    proof_sha3: Option<String>,
    layout_summary: Option<Value>,
    peak_requested_bytes: usize,
    peaks: BTreeMap<&'static str, usize>,
}

impl Options {
    fn benchmark_row(&self, cell: &Cell) -> Result<RegistrationDescriptor, DomainError> {
        let configuration = cell.configuration;
        match self.opening {
            _ if !configuration.m() => rows::benchmark_for_configuration(
                configuration,
                ProgramMode::Committed,
                ContinuationScope::SingleOnly,
            ),
            BenchmarkOpening::Default => Err(DomainError::NotAdmitted),
            BenchmarkOpening::BitZ => rows::benchmark(configuration, 2),
        }
    }

    fn parse() -> Result<Self, BenchError> {
        Self::parse_args(std::env::args().skip(1))
    }

    fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Self, BenchError> {
        let mut options = Self {
            cells: Vec::new(),
            threads: vec![1, 12],
            samples: 3,
            iterations: vec![16],
            pad_words: 0,
            elf: None,
            decode: DecodeMode::Strict,
            prepare_only: false,
            trace_statistics: false,
            details: false,
            chrome_trace: None,
            prove_cpu: false,
            opening: BenchmarkOpening::Default,
        };
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--bench" => {}
                "--bitz" => options.opening = BenchmarkOpening::BitZ,
                "--prepare-only" => options.prepare_only = true,
                "--trace-statistics" => options.trace_statistics = true,
                "--details" => options.details = true,
                "--prove-cpu" => options.prove_cpu = true,
                "--chrome-trace" => {
                    options.chrome_trace = Some(args.next().ok_or("missing Chrome trace path")?);
                }
                "--threads" => {
                    options.threads = args
                        .next()
                        .ok_or("missing threads")?
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<_, _>>()?;
                }
                "--samples" => options.samples = args.next().ok_or("missing samples")?.parse()?,
                "--iterations" => {
                    options.iterations = args
                        .next()
                        .ok_or("missing iterations")?
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<_, _>>()?;
                }
                "--pad-words" => {
                    options.pad_words = args.next().ok_or("missing pad words")?.parse()?;
                }
                "--elf" => options.elf = Some(args.next().ok_or("missing ELF path")?),
                "--decode-mode" => {
                    options.decode = match args.next().ok_or("missing mode")?.as_str() {
                        "strict" => DecodeMode::Strict,
                        "data-holes" => DecodeMode::DataHoles,
                        _ => return Err("expected strict or data-holes".into()),
                    }
                }
                _ => options.cells.push(Cell::parse(&arg)?),
            }
        }
        if options.cells.is_empty() {
            options.cells.push(Cell::parse("real_programs/input-loop")?);
        }
        if options.samples == 0
            || options.threads.is_empty()
            || options.threads.contains(&0)
            || options.iterations.is_empty()
        {
            return Err("nonempty positive threads and samples required".into());
        }
        if options.chrome_trace.is_some()
            && (options.cells.len() != 1
                || options.threads.len() != 1
                || options.iterations.len() != 1
                || options.samples != 1
                || options.details
                || options.prepare_only)
        {
            return Err("--chrome-trace requires one proving sample and conflicts with --details and --prepare-only".into());
        }
        Ok(options)
    }

    /// Samples alternate between cells: each sample index proves every cell once,
    /// in argument order, before the next index begins.
    #[expect(clippy::print_stdout, reason = "benchmark emits measurements")]
    fn run<S: BitsCommitmentProver>(
        self,
        setup: impl Fn() -> (S::ProverSetup, S::VerifierSetup) + Sync,
    ) -> Result<(), BenchError>
    where
        S::VerifierSetup: Clone,
    {
        let components = self.details.then(ComponentTiming::install).transpose()?;
        for &count in &self.iterations {
            for &threads in &self.threads {
                let mut pool = ThreadPoolBuilder::new().num_threads(threads);
                if self.chrome_trace.is_some() {
                    pool = pool.thread_name(|index| format!("prover-{index}"));
                }
                let pool = pool.build()?;
                let mut reporters: Vec<_> =
                    self.cells.iter().map(|_| Reporter::default()).collect();
                for sample in 0..self.samples {
                    for (cell, reporter) in self.cells.iter().zip(&mut reporters) {
                        if let Some(components) = &components {
                            components.clear();
                        }
                        let mut result = pool.install(|| {
                            let descriptor = self.benchmark_row(cell).map_err(|error| {
                                ProgramKeyError::<S::Error>::Key(KeyError::Descriptor(error))
                            })?;
                            let admission = Admission::admit(
                                DescriptorPolicy::experimental(),
                                &descriptor.encode(),
                            )?;
                            self.sample::<S>(cell, count, &setup, &admission)
                        })?;
                        if let Some(components) = &components {
                            let totals = components.take();
                            println!("layout_summary {} threads={threads} iterations={count} sample={sample} {}", cell.context(), serde_json::to_string(&result.layout_summary)?);
                            println!("read_path_groups {} threads={threads} iterations={count} sample={sample} {}", cell.context(), serde_json::to_string(&totals.keys().filter(|name| name.starts_with("span.mext.reduce_cycles.setup.recipes[") || name.starts_with("span.mext.reduce_cycles.setup.banks[") || name.starts_with("span.mext.reduce_cycles.source_patterns[")).collect::<Vec<_>>())?);
                            println!("span_counts {} threads={threads} iterations={count} sample={sample} {:?}", cell.context(), totals.iter().map(|(name, total)| (name, total.count)).collect::<BTreeMap<_, _>>());
                            println!("span_live_bytes {} threads={threads} iterations={count} sample={sample} {}", cell.context(), serde_json::to_string(&totals.iter().map(|(name, total)| (name, &total.live_bytes)).collect::<BTreeMap<_, _>>())?);
                            result.phases.extend(
                                totals
                                    .into_iter()
                                    .map(|(name, total)| (name, total.elapsed)),
                            );
                        }
                        println!("sample {} threads={threads} iterations={count} pad_words={} sample={sample} cycles={} log_T={} log_K_bytecode={} unaligned_accesses={} slow_path_cycles={} iteration_instructions={:?} padded={} trace_statistics={:?} ram_accesses={:?} ram_domain={} decode={:?} scheme=WhirBits proof_bytes={:?} proof_sha3={} peak_requested_bytes={} trace_peak_bytes={} admit_adapt_peak_bytes={} trace_adapt_peak_bytes={} construct_prove_peak_bytes={:?}", cell.context(), self.pad_words, result.cycles, result.log_T, result.log_K_bytecode, result.unaligned_accesses, result.slow_path_cycles, match cell.source { Source::Loop(access) => Some(access.iteration_instructions()), _ => None }, result.padded, self.trace_statistics.then_some((result.bytecode, result.ram)), self.trace_statistics.then_some(result.ram_accesses), result.domain, self.decode, result.proof_bytes, result.proof_sha3.as_deref().unwrap_or("-"), result.peak_requested_bytes, result.peaks["trace"], result.peaks["admit_adapt"], result.peaks["trace_adapt"], result.peaks.get("construct_prove"));
                        if sample == 0 && self.trace_statistics {
                            println!("instruction_mix={:?}", result.mix);
                            println!("family_records_md_mg={:?}", result.family_records);
                        }
                        if let Some(trace_statistics) = result.trace_statistics {
                            println!("trace_statistics={trace_statistics}");
                        }
                        reporter.sample(
                            &format!(
                                "{} threads={threads} iterations={count} sample={sample}",
                                cell.context()
                            ),
                            result.phases,
                        );
                    }
                }
                for (cell, reporter) in self.cells.iter().zip(reporters) {
                    reporter.finish(&format!(
                        "{} threads={threads} iterations={count}",
                        cell.context()
                    ));
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::unwrap_used,
        clippy::print_stdout,
        reason = "a poisoned measurement mutex fails the run, and the allocation measurement \
                  is restored after every phase boundary; the benchmark emits proof CPU time"
    )]
    fn sample<S: BitsCommitmentProver>(
        &self,
        cell: &Cell,
        count: u32,
        setup: &(impl Fn() -> (S::ProverSetup, S::VerifierSetup) + Sync),
        admission: &Admission,
    ) -> Result<Sample, BenchError>
    where
        S::VerifierSetup: Clone,
    {
        let trace = self
            .chrome_trace
            .as_ref()
            .map(|path| {
                let file = File::create(path)?;
                let cpu = TraceCpu::default();
                let memory = ProfileMemory::default();
                let (layer, guard) = ChromeLayerBuilder::new()
                    .writer(file)
                    .include_args(true)
                    .include_locations(false)
                    .build();
                tracing::subscriber::set_global_default(
                    Registry::default()
                        .with(cpu.clone())
                        .with(memory.clone())
                        .with(layer),
                )?;
                Ok::<_, BenchError>((path, guard, cpu, memory))
            })
            .transpose()?;
        let mut allocations = Some(AllocationMeasurement::begin());
        let mut peaks = BTreeMap::new();
        let mut peak_requested_bytes = 0;
        let (scheme, verifier) = setup();
        let clock: Clock = Arc::new(Mutex::new([Duration::ZERO; 2]));
        let mut run = cell.run(count)?;
        if let Some(path) = &self.elf {
            run.elf = std::fs::read(path)?;
        }
        let run = run.padded(self.pad_words)?;
        let mut phase = "preprocess";
        let mut start = Instant::now();
        let mut phases = BTreeMap::new();
        let mut rows_seen = HashSet::new();
        let mut ram_seen = HashSet::new();
        let mut ram_accesses = 0_usize;
        let mut mix = BTreeMap::new();
        let mut preparation_span = None;
        let prepared = {
            let mut observe = |event: PreparationEvent<'_>| {
                if !matches!(event, PreparationEvent::Rows { .. }) {
                    drop(preparation_span.take());
                }
                let span = match event {
                    PreparationEvent::Preprocess => Some(tracing::info_span!("bench.preprocess")),
                    PreparationEvent::Trace => Some(tracing::info_span!("bench.trace")),
                    PreparationEvent::Adapt => Some(tracing::info_span!("bench.adapt")),
                    PreparationEvent::TraceAdapt => Some(tracing::info_span!("bench.trace_adapt")),
                    PreparationEvent::Construct => Some(tracing::info_span!("bench.construct")),
                    PreparationEvent::Adapted | PreparationEvent::Complete => None,
                    PreparationEvent::Rows { .. } => None,
                };
                if let Some(span) = span {
                    preparation_span = Some(span.entered());
                }
                let segment = match event {
                    PreparationEvent::Trace => Some("preprocess"),
                    PreparationEvent::Adapt => Some("trace"),
                    PreparationEvent::TraceAdapt => Some("admit_adapt"),
                    PreparationEvent::Construct => Some("trace_adapt"),
                    _ => None,
                };
                if let Some(segment) = segment {
                    let (stats, peak) = allocations.take().unwrap().finish_with_peak();
                    peak_requested_bytes = peak.max(peak_requested_bytes);
                    let _ = peaks.insert(segment, stats.peak_bytes);
                    allocations = Some(AllocationMeasurement::begin());
                }
                let next = match event {
                    PreparationEvent::Preprocess => "preprocess",
                    PreparationEvent::Trace => "trace",
                    PreparationEvent::Rows { bytecode, rows } => {
                        let _ = phases.insert(phase.to_owned(), start.elapsed());
                        if !self.trace_statistics {
                            return;
                        }
                        let names: Vec<_> = bytecode
                            .rows()
                            .iter()
                            .map(|row| row.variant.map(|variant| format!("{variant:?}")))
                            .collect();
                        for row in rows {
                            let index = row.instruction_index() as usize;
                            let _ = rows_seen.insert(index);
                            if let Some(Some(name)) = names.get(index) {
                                *mix.entry(name.clone()).or_insert(0_usize) += 1;
                            }
                            match row.ram_access() {
                                RamAccess::Read(access) => {
                                    ram_accesses += 1;
                                    let _ = ram_seen.insert(access.address);
                                }
                                RamAccess::Write(access) => {
                                    ram_accesses += 1;
                                    let _ = ram_seen.insert(access.address);
                                }
                                RamAccess::NoOp => {}
                            }
                        }
                        return;
                    }
                    PreparationEvent::Adapt => "admit_adapt",
                    PreparationEvent::Adapted => {
                        let _ = phases.insert(phase.to_owned(), start.elapsed());
                        return;
                    }
                    PreparationEvent::TraceAdapt => "trace_adapt_total",
                    PreparationEvent::Construct => "construct",
                    PreparationEvent::Complete => {
                        let _ = phases.insert(phase.to_owned(), start.elapsed());
                        return;
                    }
                };
                if !matches!(
                    event,
                    PreparationEvent::Preprocess
                        | PreparationEvent::Adapt
                        | PreparationEvent::TraceAdapt
                ) {
                    let _ = phases.insert(phase.to_owned(), start.elapsed());
                }
                phase = next;
                start = Instant::now();
            };
            profile_keccak::prepare::<Timed<S>>(
                &run.elf,
                run.config,
                self.decode,
                cell.configuration,
                &run.input,
                ProgramMode::Committed,
                (scheme, Arc::clone(&clock)),
                verifier,
                &mut observe,
                admission,
            )?
        };
        drop(preparation_span);

        if let Some(expected) = run.output {
            if prepared.statement.device.outputs != expected {
                return Err("guest output differs".into());
            }
        }
        let family_records = if self.trace_statistics {
            let calls = match prepared.witness.trace() {
                WitnessTraceRef::Narrow(trace) => family::calls(&trace.reader())?,
                WitnessTraceRef::Wide(trace) => family::calls(&trace.reader())?,
            };
            let direct = calls
                .iter()
                .filter(|call| matches!(call.mode, Mode::Mul(opcode) if opcode.direct()))
                .count();
            Some([direct, calls.len() - direct])
        } else {
            None
        };
        let mut proof_bytes = None;
        let mut proof_sha3 = None;
        let mut layout_summary = None;
        if !self.prepare_only {
            let driver = Driver::new();

            let start = Instant::now();
            let measure_cpu = self.prove_cpu || self.chrome_trace.is_some();
            let cpu_start = measure_cpu
                .then(|| cpu_time(CLOCK_PROCESS_CPUTIME_ID))
                .flatten();
            let proving_span = tracing::info_span!("bench.prove").entered();
            let result = driver.prove::<Timed<S>>(
                &prepared.preprocessing,
                &prepared.statement,
                &prepared.witness,
            );
            drop(proving_span);
            let proving = start.elapsed();
            let cpu_end = cpu_start
                .and_then(|start| cpu_time(CLOCK_PROCESS_CPUTIME_ID).map(|end| end - start));
            if measure_cpu {
                println!("prove_process_cpu_ns={cpu_end:?}");
            }
            let (bytes, walls) = result?;
            let (stats, peak) = allocations.take().unwrap().finish_with_peak();
            peak_requested_bytes = peak.max(peak_requested_bytes);
            let _ = peaks.insert("construct_prove", stats.peak_bytes);
            if self.details {
                let checked = inspect_checked(
                    &bytes,
                    prepared.preprocessing.verifier(),
                    &prepared.statement,
                )?;
                layout_summary = Some(real_layout::summary(&checked));
            }
            proof_bytes = Some(bytes.len());
            proof_sha3 = Some(proof_digest(&bytes));
            let _ = phases.insert("prove_total".into(), proving);
            phases.extend(walls);
            let [commit, opening] = *clock.lock().unwrap();
            let _ = phases.insert("commit".into(), commit);
            let _ = phases.insert("open".into(), opening);
            let _ = phases.insert(
                "reductions_admission".into(),
                proving.saturating_sub(commit + opening),
            );

            driver.record_phases(&mut phases, self.details);

            let pp = prepared.preprocessing.verifier();
            let request = || {
                VerifyRequest::bytes(
                    pp,
                    &prepared.statement,
                    &bytes,
                    ByteAdmission::Execution,
                    Single::default(),
                )
            };
            let reads = ProofReads::capture(|| verify(request()))?;
            let decode_start = Instant::now();
            reads.replay(&bytes, || {
                Ok(inspect(&bytes, pp, &prepared.statement)?.body_offset())
            })?;
            let _ = phases.insert("decode".into(), decode_start.elapsed());
            let verification_span = tracing::info_span!("bench.verify").entered();
            let start = Instant::now();
            verify(request())?;
            let verification = start.elapsed();
            drop(verification_span);
            let _ = phases.insert("verify".into(), verification);
        } else {
            let (_, peak) = allocations.take().unwrap().finish_with_peak();
            peak_requested_bytes = peak.max(peak_requested_bytes);
        }
        if let Some((path, guard, cpu, memory)) = trace {
            drop(guard);
            cpu.write_sidecar(path);
            memory.write_sidecar(path);
        }
        let total: Duration = [
            "preprocess",
            "trace",
            "admit_adapt",
            "construct",
            "commit",
            "open",
            "reductions_admission",
        ]
        .into_iter()
        .filter_map(|name| phases.get(name))
        .copied()
        .sum();
        let pipeline: Duration = ["admit_adapt", "construct", "prove_total"]
            .into_iter()
            .filter_map(|name| phases.get(name))
            .copied()
            .sum();
        let _ = phases.insert("pipeline_total".into(), pipeline);
        let trace_adapt_pipeline: Duration = ["trace_adapt_total", "construct", "prove_total"]
            .into_iter()
            .filter_map(|name| phases.get(name))
            .copied()
            .sum();
        let _ = phases.insert("trace_adapt_pipeline_total".into(), trace_adapt_pipeline);
        let _ = phases.insert("phase_sum".into(), total);

        let trace_statistics = self
            .trace_statistics
            .then(|| trace_statistics(&prepared.witness));

        Ok(Sample {
            phases,
            cycles: prepared.cycles,
            log_T: prepared.witness.trace_exponent().unwrap().get(),
            log_K_bytecode: prepared.witness.layout().log_K_bytecode(),
            unaligned_accesses: prepared.unaligned_accesses,
            slow_path_cycles: prepared.slow_path_cycles,
            padded: prepared.witness.bits().len(),
            bytecode: rows_seen.len(),
            ram: ram_seen.len(),
            ram_accesses,
            mix,
            family_records,
            domain: prepared.witness.final_ram().len(),
            trace_statistics,
            proof_bytes,
            proof_sha3,
            layout_summary,
            peak_requested_bytes,
            peaks,
        })
    }
}
fn proof_digest(bytes: &[u8]) -> String {
    Sha3_256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}

#[expect(clippy::print_stdout, reason = "digest command emits proof evidence")]
fn binary_digests() -> Result<(), BenchError> {
    for configuration in
        binary_multiply::configurations().filter(|configuration| !configuration.zicclsm())
    {
        let admission = Admission::fixture::<WhirBits>(configuration, ProgramMode::Committed);
        let prepared = binary_multiply::prepare_with_scheme::<WhirBits>(
            configuration,
            ProgramMode::Committed,
            (),
            &admission,
        );
        let bytes = prove::<WhirBits>(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        )?;
        verify(VerifyRequest::bytes(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            &bytes,
            ByteAdmission::Execution,
            Single::default(),
        ))?;
        println!(
            "binary_digest configuration={configuration} proof_bytes={} proof_sha3={}",
            bytes.len(),
            proof_digest(&bytes)
        );
    }
    Ok(())
}

fn main() -> Result<(), BenchError> {
    if std::env::args().nth(1).as_deref() == Some("--prepared-context") {
        return prepared_context::run();
    }
    if std::env::args().nth(1).as_deref() == Some("--ethblock-census") {
        return ethblock::census();
    }
    if std::env::args().nth(1).as_deref() == Some("--ethblock-precompile-census") {
        return ethblock::precompiles::run();
    }
    if std::env::args().nth(1).as_deref() == Some("--ethblock-observed-calls") {
        return ethblock::precompiles::observed_calls::run();
    }
    if std::env::args().nth(1).as_deref() == Some("--m-census") {
        return m_guests::census();
    }
    if std::env::args().nth(1).as_deref() == Some("--binary-digests") {
        return binary_digests();
    }
    Options::parse()?.run::<WhirBits>(|| ((), ()))
}

#[cfg(test)]
#[path = "support/real/programs_tests.rs"]
mod tests;
