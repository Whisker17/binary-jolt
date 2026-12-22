//! Valid CPU chunk/Single runs and a same-height RV64I WHIR opening control.
//! Invoke the built binary under the benchmark lock; each process emits JSON lines.
//!
//! Build the guests with `benches/guests/continuations/build.sh <elf-directory>`,
//! then build the `continuations_cpu` release bench with `test-utils`. A small
//! checked join uses `continuations_cpu --elf <elf-directory>/fibonacci.elf
//! --guest fibonacci --count 600 --log-t 12`; add `--command census` for sizing only.
//! `--command whir --log-t <n_c-2>` measures an opening inside a verified RV64I
//! Public proof with the same 256-bit raw table dimensions as a snapshot.
//! `--command snapshot --log-t <n_c-2>` measures a snapshot and its certificate.
#![expect(
    non_snake_case,
    reason = "protocol dimensions retain mathematical names"
)]

#[expect(dead_code, reason = "the benchmark uses allocation totals only")]
#[path = "../../../../binary-jolt-kernels/benches/support/allocator_counting.rs"]
pub(super) mod allocator;
#[expect(
    dead_code,
    reason = "the control uses only a few instruction encodings"
)]
#[path = "../../../../binary-jolt-arith/tests/suite/common/asm.rs"]
pub(super) mod asm;
#[path = "../peak_rss.rs"]
mod process;
use binary_jolt_verifier::admission::{
    descriptor::{rows, ContinuationScope},
    Admission, ContinuationPolicy, DescriptorPolicy,
};
use binary_jolt_verifier::join::{compose, FlatDecoded, NoObserver};
pub(super) use process::peak_rss;
mod continuation_snapshot;
mod control;
#[path = "../real/commitment.rs"]
mod real_commitment;
#[path = "../../guests/continuations/straddle_mix.rs"]
mod straddle_mix;

use allocator::AllocationMeasurement;
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::BitsCommitmentProver,
    continuation::{ChunkBuilder, DeclarationRule},
    plane::BinaryJoltWitness,
    prover::{prove_admitted_in, CpuBackend, ProverPreprocessing, WitnessAdmission},
};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{segment::Scout, BinaryJoltProgram};
use binary_jolt_verifier::{
    hash_suite::HashSuite,
    join::{ChunkProof, ExecutionStatement},
    program::{MachineConfig, ProgramMode},
    proof::inspect,
    snapshot::{verify_certificate, SnapshotContext},
    statement::Statement,
    transcript::Identity,
    verifier::{verify, Chunk, VerifyRequest},
    whir::WhirBits,
};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_program::execution::TraceInputs;
use rayon::ThreadPoolBuilder;
use serde_json::{json, Value};
use sha3::{Digest, Sha3_256};
use std::{
    collections::BTreeMap,
    error::Error,
    fmt::{Debug, Formatter, Result as FmtResult, Write as _},
    io::{self, Write},
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};
use thiserror::Error as ThisError;
use tracing::{
    field::{Field, Visit},
    span::{Attributes, Id},
    Subscriber,
};
use tracing_subscriber::{
    layer::{Context, SubscriberExt},
    registry::{LookupSpan, Registry},
    Layer,
};

/// The non-streaming CPU path collects every planned cut for one flat join, so its
/// experimental continuation policy caps the run at 256 chunks.
const CPU_CHUNK_CAP: u32 = 256;

type BenchError = Box<dyn Error + Send + Sync>;

/// Every command name either entry point dispatches on; anything else would
/// silently fall through to the default proving run.
const COMMANDS: [&str; 5] = ["sample", "census", "witness", "whir", "snapshot"];
const STAGED_OPTIONS_MESSAGE: &str = "staged requires CPU streaming M+Keccak with isolated --sample-chunks or RV64IM+Zicclsm with --complete";

#[derive(ThisError, PartialEq, Eq)]
#[error("{}", STAGED_OPTIONS_MESSAGE)]
pub(super) enum CompleteModeConflict {
    Configuration,
    SelectedChunk,
    Command,
}

#[derive(Debug, ThisError)]
#[error("--scoped-row requires an advised complete CPU jeth stream with profile 63")]
pub(super) struct ScopedRowRequired;

// `main` prints errors with `Debug`. Preserve the quoted CLI diagnostic.
impl Debug for CompleteModeConflict {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        Debug::fmt(STAGED_OPTIONS_MESSAGE, f)
    }
}

type TimedProof = (Vec<u8>, BTreeMap<String, f64>, f64);

#[derive(Clone, Default)]
pub(crate) struct Spans(Arc<Mutex<SpanTimes>>);
#[derive(Default)]
struct SpanTimes {
    phases: BTreeMap<String, f64>,
    core_start: BTreeMap<usize, Instant>,
    after_admit: BTreeMap<usize, Instant>,
}
struct Interval {
    chunk: usize,
    name: &'static str,
    start: Option<Instant>,
}
struct ChunkField(usize);
impl Visit for ChunkField {
    fn record_debug(&mut self, _field: &Field, _value: &dyn Debug) {}
    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "chunk" {
            self.0 = value as usize;
        }
    }
}
impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Spans {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if !attrs.metadata().name().starts_with("continuation.")
            && !attrs.metadata().name().starts_with("trace.")
            && !attrs.metadata().name().starts_with("rv64i.")
            && !attrs.metadata().name().starts_with("mext.")
            && !attrs.metadata().name().starts_with("bitz.")
        {
            return;
        }
        if let Some(span) = ctx.span(id) {
            let chunk = span
                .parent()
                .and_then(|parent| parent.extensions().get::<Interval>().map(|i| i.chunk))
                .unwrap_or(0);
            let mut field = ChunkField(chunk);
            attrs.record(&mut field);
            span.extensions_mut().insert(Interval {
                chunk: field.0,
                name: attrs.metadata().name(),
                start: None,
            });
        }
    }
    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            if let Some(i) = span.extensions_mut().get_mut::<Interval>() {
                let start = Instant::now();
                i.start = Some(start);
                if i.name == "rv64i.admit" {
                    // The producer can admit the next chunk during this proof.
                    let _ = self
                        .0
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .core_start
                        .insert(i.chunk, start);
                }
                if i.name == "continuation.prove.total" {
                    // A chunk admitted ahead waits for the previous proof, so
                    // its core interval resumes at the end of admission when
                    // its own proof starts.
                    let mut times = self.0.lock().unwrap_or_else(PoisonError::into_inner);
                    if let (Some(&admit), Some(&admitted)) = (
                        times.core_start.get(&i.chunk),
                        times.after_admit.get(&i.chunk),
                    ) {
                        if let Some(resumed) = start.checked_sub(admitted.duration_since(admit)) {
                            let _ = times.core_start.insert(i.chunk, resumed);
                            let _ = times.after_admit.insert(i.chunk, start);
                        }
                    }
                }
                if i.name == "rv64i.commit" {
                    let mut times = self.0.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(start) = times.after_admit.remove(&i.chunk) {
                        let _ = times.phases.insert(
                            format!("{}:before_commit", i.chunk),
                            start.elapsed().as_secs_f64(),
                        );
                    }
                }
            }
        }
    }
    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            if let Some(i) = span.extensions_mut().get_mut::<Interval>() {
                if let Some(start) = i.start.take() {
                    let mut times = self.0.lock().unwrap_or_else(PoisonError::into_inner);
                    *times
                        .phases
                        .entry(format!("{}:{}", i.chunk, i.name))
                        .or_default() += start.elapsed().as_secs_f64();
                    if i.name == "rv64i.admit" {
                        let _ = times.after_admit.insert(i.chunk, Instant::now());
                    }
                    if i.name == "rv64i.kernels_finish" {
                        if let Some(start) = times.core_start.remove(&i.chunk) {
                            let _ = times.phases.insert(
                                format!("{}:core_prove", i.chunk),
                                start.elapsed().as_secs_f64(),
                            );
                        }
                    }
                }
            }
        }
    }
}
impl Spans {
    pub(crate) fn take(&self, chunk: Option<usize>) -> BTreeMap<String, f64> {
        let mut times = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(index) = chunk else {
            return std::mem::take(&mut times.phases);
        };
        let prefix = format!("{index}:");
        let keys: Vec<_> = times
            .phases
            .keys()
            .filter(|key| key.starts_with(&prefix))
            .cloned()
            .collect();
        keys.into_iter()
            .filter_map(|key| times.phases.remove(&key).map(|v| (key, v)))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Device {
    #[default]
    Cpu,
    Cuda,
}

#[derive(Clone)]
pub(crate) struct Options {
    pub(super) device: Device,
    pub(super) proof_digests: Option<PathBuf>,
    pub(super) symbol_census: bool,
    pub(super) sample_chunks: Option<Vec<usize>>,
    pub(super) family_protocol: String,
    pub(super) prefix: bool,
    pub(super) samples: usize,
    pub(super) chrome_trace: Option<PathBuf>,
    /// `--window-chunks` chose `sample_chunks` as one consecutive range, proved
    /// while a producer thread traces the next chunk.
    pub(super) window: bool,
    pub(super) untrusted_advice: bool,
    pub(super) scoped_row: bool,
    pub(super) continuation_cap: Option<u32>,
    pub(super) run_profile: Option<PathBuf>,
    pub(super) declaration: DeclarationRule,
    pub(super) seed_cuts: Option<PathBuf>,
    pub(super) fixed_window: bool,
    pub(super) suite: HashSuite,
    pub(super) input_bin: Option<String>,
    pub(super) expected_output: Option<String>,
    pub(super) trace_parallel: bool,
    pub(super) guest: String,
    pub(super) elf: String,
    pub(super) command: String,
    pub(super) count: u64,
    pub(super) seed: u64,
    pub(super) log_T: u8,
    pub(super) configuration: Configuration,
    pub(super) threads: usize,
    pub(super) scale: u64,
    pub(super) scaled: bool,
    pub(super) chunks: Option<usize>,
    pub(super) complete: bool,
    pub(super) memory_spans: bool,
    pub(super) baseline: Option<String>,
    pub(super) directory: Option<PathBuf>,
}
impl Options {
    pub(super) fn complete_staged(&self) -> bool {
        self.complete && self.family_protocol == "staged"
    }

    pub(super) fn read() -> Result<Self, BenchError> {
        Self::parse(std::env::args().skip(1).collect())
    }
    pub(super) fn parse(mut arguments: Vec<String>) -> Result<Self, BenchError> {
        let mut xbigint = false;
        let mut xgf128 = false;
        let mut zbc = false;
        arguments.retain(|arg| match arg.as_str() {
            "--xbigint" => {
                xbigint = true;
                false
            }
            "--xgf128" => {
                xgf128 = true;
                false
            }
            "--zbc" => {
                zbc = true;
                false
            }
            _ => true,
        });
        let mut options = Self::parse_base(arguments)?;
        if options.scoped_row && !options.untrusted_advice {
            return Err(ScopedRowRequired.into());
        }
        if (xgf128 || zbc) && !options.scoped_row {
            return Err(ScopedRowRequired.into());
        }
        if xbigint {
            if !options.untrusted_advice {
                return Err("--xbigint requires an advised complete CPU stream".into());
            }
            options.configuration = options.configuration.with(Addon::Xbigint);
        }
        if xgf128 {
            options.configuration = options.configuration.with(Addon::Xgf128);
        }
        if zbc {
            options.configuration = options.configuration.with(Addon::Zbc);
        }
        Ok(options)
    }

    fn parse_base(arguments: Vec<String>) -> Result<Self, BenchError> {
        let stream = arguments.iter().any(|arg| arg == "--stream");
        let mut args = arguments.into_iter();
        let mut fields = BTreeMap::new();
        let mut memory_spans = false;
        let mut complete = false;
        let mut trace_parallel = false;
        let mut symbol_census = false;
        let mut keccak = false;
        let mut prefix = false;
        let mut untrusted_advice = false;
        let mut scoped_row = false;
        let mut fixed_window = false;
        while let Some(key) = args.next() {
            if key == "--untrusted-advice" {
                untrusted_advice = true;
                continue;
            }
            if key == "--scoped-row" {
                scoped_row = true;
                continue;
            }
            if key == "--fixed-window" {
                fixed_window = true;
                continue;
            }
            if key == "--prefix" {
                prefix = true;
                continue;
            }
            if key == "--keccak" {
                keccak = true;
                continue;
            }
            if key == "--symbol-census" {
                symbol_census = true;
                continue;
            }
            if key == "--parallel-trace" {
                trace_parallel = true;
                continue;
            }
            if key == "--memory-spans" {
                memory_spans = true;
                continue;
            }
            if key == "--complete" {
                complete = true;
                continue;
            }
            if key == "--bench" || key == "--stream" {
                continue;
            }
            if !matches!(
                key.as_str(),
                "--sample-chunks"
                    | "--samples"
                    | "--chrome-trace"
                    | "--family-protocol"
                    | "--window-chunks"
                    | "--continuation-cap"
                    | "--run-profile"
                    | "--declaration"
                    | "--seed-cuts"
                    | "--hash-suite"
                    | "--input-bin"
                    | "--expected-output"
                    | "--device"
                    | "--proof-digests"
                    | "--guest"
                    | "--elf"
                    | "--command"
                    | "--count"
                    | "--seed"
                    | "--log-t"
                    | "--configuration"
                    | "--threads"
                    | "--scale"
                    | "--input-scale"
                    | "--chunks"
                    | "--baseline"
                    | "--output"
                    | "--input"
            ) {
                return Err(format!("unknown argument: {key}").into());
            }
            let value = args.next().ok_or("expected a value after each option")?;
            let _ = fields.insert(key, value);
        }
        let get = |key: &str, fallback: &str| {
            fields
                .get(key)
                .cloned()
                .unwrap_or_else(|| fallback.to_owned())
        };
        let mut configuration = match get("--configuration", "rv64im_zicclsm").as_str() {
            "rv64im" => Configuration::RV64I.with(Addon::M),
            "rv64im_zicclsm" => Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm),
            "rv64i" => Configuration::RV64I,
            "rv64i_zicclsm" => Configuration::RV64I.with(Addon::Zicclsm),
            _ => return Err("expected rv64im, rv64im_zicclsm, rv64i or rv64i_zicclsm".into()),
        };
        if keccak {
            configuration = configuration.with(Addon::Xkeccak);
        }
        if untrusted_advice && get("--elf", "").is_empty() {
            return Err("--untrusted-advice requires an ELF".into());
        }
        if untrusted_advice && !cfg!(feature = "trace-timing") {
            return Err("--untrusted-advice requires trace-timing".into());
        }
        if keccak && (get("--guest", "fibonacci") != "jeth" || get("--elf", "").is_empty()) {
            return Err("--keccak requires --guest jeth and an ELF".into());
        }
        let device = match get("--device", "cpu").as_str() {
            "cpu" => Device::Cpu,
            "cuda" => Device::Cuda,
            _ => return Err("expected --device cpu or cuda".into()),
        };
        let command = get("--command", "sample");
        if !COMMANDS.contains(&command.as_str()) {
            return Err(format!(
                "unknown --command {command}; expected one of {}",
                COMMANDS.join(", ")
            )
            .into());
        }
        if device == Device::Cuda && command != "sample" {
            return Err(format!("--device cuda requires --command sample, got {command}").into());
        }
        let scaled = fields.contains_key("--input-scale") || fields.contains_key("--scale");
        if fields.contains_key("--input-scale") && fields.contains_key("--scale") {
            return Err("use only one of --scale and --input-scale".into());
        }
        let legacy = get("--elf", "").is_empty() && stream;
        if symbol_census && get("--command", "sample") != "census" {
            return Err("--symbol-census requires --command census".into());
        }
        let window = fields.contains_key("--window-chunks");
        if window && fields.contains_key("--sample-chunks") {
            return Err("use only one of --sample-chunks and --window-chunks".into());
        }
        let sample_chunks = match fields.get("--window-chunks") {
            Some(text) => {
                let (first, last) = text
                    .split_once('-')
                    .ok_or("--window-chunks expects FIRST-LAST")?;
                let (first, last) = (first.parse::<usize>()?, last.parse::<usize>()?);
                if last <= first || last - first >= 16 {
                    return Err("--window-chunks expects 2–16 increasing chunks FIRST-LAST".into());
                }
                Some((first..=last).collect())
            }
            None => fields
                .get("--sample-chunks")
                .map(|text| {
                    text.split(',')
                        .map(str::parse::<usize>)
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()?,
        };
        let guest = if legacy {
            "input-loop".to_owned()
        } else {
            get("--guest", "fibonacci")
        };
        let complete = complete || scaled;
        let default_family_protocol =
            if stream && !legacy && !keccak && guest != "jeth" && configuration.m() && complete {
                "staged"
            } else {
                "legacy"
            };
        let options = Self {
            device,
            proof_digests: fields.get("--proof-digests").map(PathBuf::from),
            symbol_census,
            sample_chunks,
            family_protocol: get("--family-protocol", default_family_protocol),
            prefix,
            samples: get("--samples", "1").parse()?,
            chrome_trace: fields.get("--chrome-trace").map(PathBuf::from),
            window,
            untrusted_advice,
            scoped_row,
            continuation_cap: fields
                .get("--continuation-cap")
                .map(|x| x.parse())
                .transpose()?,
            run_profile: fields
                .get("--run-profile")
                .filter(|x| *x != "generated")
                .map(PathBuf::from),
            declaration: match get("--declaration", "trial").as_str() {
                "trial" => DeclarationRule::Trial,
                "profile" => DeclarationRule::Profile,
                _ => return Err("--declaration expects trial or profile".into()),
            },
            seed_cuts: fields.get("--seed-cuts").map(PathBuf::from),
            fixed_window,
            suite: match get("--hash-suite", "sha3").as_str() {
                "sha3" => HashSuite::Sha3_256,
                "keccak" => HashSuite::Keccak256,
                _ => return Err("--hash-suite expects sha3 or keccak".into()),
            },
            input_bin: fields.get("--input-bin").cloned(),
            expected_output: fields.get("--expected-output").cloned(),
            trace_parallel,
            scaled,
            chunks: fields.get("--chunks").map(|v| v.parse()).transpose()?,
            complete,
            memory_spans,
            baseline: fields.get("--baseline").cloned(),
            directory: fields.get("--output").map(PathBuf::from),
            guest,
            elf: get("--elf", ""),
            command,
            count: if legacy {
                get("--input", "128").parse()?
            } else {
                get("--count", "1").parse()?
            },
            seed: get("--seed", "5").parse()?,
            log_T: get("--log-t", if legacy { "7" } else { "22" }).parse()?,
            configuration: if legacy {
                Configuration::RV64I
            } else {
                configuration
            },
            threads: get("--threads", "16").parse()?,
            scale: get("--input-scale", &get("--scale", "1")).parse()?,
        };
        if options.guest == "straddle-mix"
            && (!options.configuration.m() || !options.configuration.zicclsm())
        {
            return Err("--guest straddle-mix requires rv64im_zicclsm".into());
        }
        if options.fixed_window && options.seed_cuts.is_none() {
            return Err("--fixed-window requires --seed-cuts".into());
        }
        if !scoped_row
            && (options.continuation_cap.is_some()
                || fields.contains_key("--hash-suite")
                || options.seed_cuts.is_some())
        {
            return Err(ScopedRowRequired.into());
        }
        if options.continuation_cap == Some(0) {
            return Err("--continuation-cap must be positive".into());
        }
        if options.seed_cuts.is_some()
            && (options.command != "census"
                || fields.contains_key("--run-profile")
                || fields.contains_key("--declaration"))
        {
            return Err(
                "--seed-cuts requires a census without a run profile or declaration".into(),
            );
        }
        if (fields.contains_key("--run-profile") || fields.contains_key("--declaration"))
            && (!stream || (!scoped_row && options.run_profile.is_none()))
        {
            return Err("a non-production stream requires an explicit profile file".into());
        }
        if !matches!(
            options.family_protocol.as_str(),
            "legacy" | "production" | "bitz" | "staged"
        ) {
            return Err("--family-protocol expects legacy, production, bitz or staged".into());
        }
        if options.untrusted_advice
            && (!stream || !keccak || options.guest != "jeth" || !options.complete_staged())
        {
            return Err("--untrusted-advice requires the scoped staged registration in a complete Keccak stream".into());
        }
        if options.guest == "jeth"
            && options.command == "sample"
            && options.configuration.m()
            && options.family_protocol == "bitz"
        {
            return Err("Jeth sampling requires --family-protocol staged".into());
        }
        if options.samples == 0
            || ((options.prefix || options.samples != 1 || options.chrome_trace.is_some())
                && (options.sample_chunks.is_none() || options.command != "sample"))
        {
            return Err(
                "positive --samples, --prefix and --chrome-trace require selected chunk sampling"
                    .into(),
            );
        }
        if options.family_protocol == "staged" {
            if !stream {
                return Err(STAGED_OPTIONS_MESSAGE.into());
            }
            if options.complete {
                if legacy
                    || !configuration.m()
                    || (keccak && !configuration.zicclsm())
                    || (!keccak && options.guest == "jeth")
                {
                    return Err(CompleteModeConflict::Configuration.into());
                }
                if options.sample_chunks.is_some() {
                    return Err(CompleteModeConflict::SelectedChunk.into());
                }
                let advised_cpu_census = options.untrusted_advice && options.command == "census";
                if !matches!(options.command.as_str(), "sample" | "witness") && !advised_cpu_census
                {
                    return Err(CompleteModeConflict::Command.into());
                }
            } else if !keccak
                || !configuration.m()
                || options.command != "sample"
                || options.sample_chunks.is_none()
                || options.window
            {
                return Err(STAGED_OPTIONS_MESSAGE.into());
            }
        }
        if let Some(indices) = &options.sample_chunks {
            let chunks = options.chunks.ok_or("--sample-chunks requires --chunks")?;
            if !keccak
                || !stream
                || options.command != "sample"
                || options.complete
                || options.directory.is_some()
                || options.baseline.is_some()
                || indices.len() < if options.window { 2 } else { 1 }
                || indices.len() > if options.window { 16 } else { 3 }
                || indices.windows(2).any(|pair| pair[0] >= pair[1])
                || indices.iter().any(|&index| index >= chunks)
            {
                return Err("--sample-chunks and --window-chunks require streaming Keccak sampling, 1–3 increasing indices (2–16 in a window) below --chunks, and no complete/output/baseline options".into());
            }
        }
        if fields.contains_key("--family-protocol")
            && options.sample_chunks.is_none()
            && !options.complete_staged()
        {
            return Err(
                "--family-protocol requires --sample-chunks or a complete staged stream".into(),
            );
        }
        if options.trace_parallel && !stream {
            return Err("--parallel-trace requires --stream".into());
        }
        Ok(options)
    }
    pub(super) fn expected(&self) -> Result<Vec<u8>, BenchError> {
        let function = match self.guest.as_str() {
            "sha2-chain" | "software-sha2-chain" => continuation_guests::software_sha2_chain,
            "secp256k1-ecdsa" | "secp256k1-ecdsa-verify" | "software-secp256k1-ecdsa-verify" => {
                continuation_guests::software_secp256k1_ecdsa_verify
            }
            "btreemap" => continuation_guests::btreemap,
            "merkle-tree" | "software-merkle-tree" => continuation_guests::software_merkle_tree,
            "large-alloc" | "portable-large-alloc" => continuation_guests::portable_large_alloc,
            "fibonacci" => continuation_guests::fibonacci,
            "straddle-mix" => straddle_mix::straddle_mix,
            _ => return Err("unknown portable workload".into()),
        };
        Ok(
            continuation_guests::scaled(function, self.count, self.seed, self.scale)
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect(),
        )
    }
}

pub(crate) fn emit(value: Value) -> Result<(), BenchError> {
    let mut output = io::stdout().lock();
    serde_json::to_writer(&mut output, &value)?;
    writeln!(output)?;
    output.flush()?;
    Ok(())
}

pub(super) fn digest(bytes: &[u8]) -> String {
    Sha3_256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            let _ = write!(&mut out, "{byte:02x}");
            out
        })
}

pub(super) fn observed<S: BitsCommitmentProver>(
    p: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    admission: Option<&WitnessAdmission>,
) -> Result<TimedProof, BenchError> {
    let mut phases = BTreeMap::new();
    let mut active: Option<(&str, Instant)> = None;
    let start = Instant::now();
    let proof = prove_admitted_in(
        p,
        statement,
        witness,
        admission,
        &BinaryJoltBackend::optimized(),
        &CpuBackend,
        &Default::default(),
        Default::default(),
        |next| {
            if let Some((name, begin)) = active.take() {
                let _ = phases.insert(name.to_owned(), begin.elapsed().as_secs_f64());
            }
            if next != "complete" {
                active = Some((next, Instant::now()));
            }
        },
    )?;
    Ok((proof, phases, start.elapsed().as_secs_f64()))
}

pub(super) fn run() -> Result<(), BenchError> {
    let options = Options::read()?;
    if options.device == Device::Cuda {
        return Err("CUDA continuation runs require --stream".into());
    }
    if options.symbol_census {
        return Err("symbol census requires --stream".into());
    }
    if options.input_bin.is_some()
        || options.expected_output.is_some()
        || options.chunks.is_some()
        || options.baseline.is_some()
        || options.directory.is_some()
        || options.proof_digests.is_some()
        || options.memory_spans
        || (options.complete && !options.scaled)
    {
        return Err("streaming options require --stream".into());
    }
    if options.scale == 0 || options.threads == 0 || !(3..=26).contains(&options.log_T) {
        return Err("invalid thread count or trace size".into());
    }
    ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build_global()?;
    let spans = Spans::default();
    tracing::subscriber::set_global_default(Registry::default().with(spans.clone()))?;
    if options.command == "whir" {
        return control::whir_control(options.log_T);
    }
    if options.command == "snapshot" {
        return continuation_snapshot::run(options.log_T, options.configuration);
    }
    let expected = options.expected()?;
    let elf = std::fs::read(&options.elf)?;
    let elf_sha3 = digest(&elf);
    let measurement = AllocationMeasurement::begin();
    let start = Instant::now();
    let mut program = preprocess_with_configuration(
        &elf,
        MemoryConfig {
            max_input_size: if options.scaled { 32 } else { 16 },
            max_output_size: 32,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 65_536,
            heap_size: 8_388_608,
            program_size: None,
        },
        DecodeMode::Strict,
        options.configuration,
    )?;
    if options.configuration.ap() {
        program.bytecode = program.bytecode.with_continuations()?;
    }
    let words = if options.scaled {
        vec![options.count, options.seed, options.scale]
    } else {
        vec![options.count, options.seed]
    };
    let input: Vec<_> = words.into_iter().flat_map(u64::to_le_bytes).collect();
    let config = program.memory_config;
    let statement = Statement {
        device: JoltDevice {
            inputs: input.clone(),
            outputs: expected,
            memory_layout: MemoryLayout::try_new(&config)?,
            ..JoltDevice::default()
        },
        continuation: None,
    };
    let preprocess = start.elapsed();
    let row = rows::fixture_for_scope(
        options.configuration,
        ProgramMode::Committed,
        ContinuationScope::TestChunks,
    )?;
    let p = ProverPreprocessing::<WhirBits>::admitted(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        &Admission::admit(
            DescriptorPolicy {
                continuation: ContinuationPolicy::Experimental {
                    chunk_cap: CPU_CHUNK_CAP,
                },
                ..DescriptorPolicy::experimental()
            },
            &row.encode(),
        )?,
        program.entry_pc,
    )?;
    let source = BinaryJoltProgram::from_elf_bytes_with_profile(
        elf,
        p.bytecode().configuration().source_profile(),
    );
    let census = options.command == "census";
    let mut witnesses = Vec::new();
    let mut snapshots = Vec::new();
    let mut log_K_ram = 0;
    let mut prepare = Duration::ZERO;
    let scout_start = Instant::now();
    let execution = ChunkBuilder::new(
        &p,
        &statement,
        TraceExponent::try_from(u64::from(options.log_T))?,
        None,
        &Default::default(),
    )?
    .plan_execution(
        |domains, image| {
            Ok(Scout::for_program(
                &source,
                p.bytecode(),
                DecodeMode::Strict,
                None,
                TraceInputs::new(input, Vec::new(), Vec::new(), config),
                domains,
                image,
            )?)
        },
        |scout| {
            if scout.device() != &statement.device {
                return Err("guest output differs from native software workload".into());
            }
            Ok(())
        },
        |assembler, plan| -> Result<bool, BenchError> {
            log_K_ram = log_K_ram.max(plan.geometry().log_K_ram);
            if !census {
                let start = Instant::now();
                let rows = plan.admitted_rows();
                let mut chunk = assembler.build_planned(plan)?;
                snapshots.extend(chunk.snapshot_out.take());
                witnesses.push((rows, chunk));
                prepare += start.elapsed();
            }
            Ok(true)
        },
    )?
    .ok_or("benchmark scout stopped before halt")?;
    let trace_s = (preprocess + scout_start.elapsed().saturating_sub(prepare)).as_secs_f64();
    let prepare_s = prepare.as_secs_f64();
    emit(
        json!({"kind":"census", "guest":options.guest,"configuration":options.configuration.to_string(),"count":options.count,"seed":options.seed,"cycles":execution.dimensions.trace_length,"log_T":options.log_T,"trace_s":trace_s,"log_K_ram":log_K_ram,"straddles":execution.straddles,"elf_sha3":elf_sha3,"output_checked":true}),
    )?;
    if census {
        let (_, peak) = measurement.finish_with_peak();
        return emit(json!({"kind":"memory","peak_requested_bytes":peak}));
    }
    let mut snapshot_sizes = Vec::new();
    for (index, snapshot) in snapshots.iter().enumerate() {
        snapshot_sizes.push(json!({"cut":index+1,"n_c":snapshot.identity().n(),"retained_encoding_bytes":snapshot.retained_encoding_bytes(),"packed_rows_bytes":std::mem::size_of_val(snapshot.rows().as_ref())}));
    }
    emit(
        json!({"kind":"prepare","seconds":prepare_s,"chunks":witnesses.len(),"cuts":snapshot_sizes,"spans":spans.take(None)}),
    )?;
    let mut chunks = Vec::new();
    let mut receipts = Vec::new();
    for (index, (block_rows, chunk)) in witnesses.into_iter().enumerate() {
        let role = chunk
            .statement
            .continuation
            .as_ref()
            .map_or("Single".to_owned(), |c| format!("{:?}", c.role()));
        let span = tracing::info_span!("continuation.proof", chunk = index).entered();
        let (proof, stages, proof_s) = observed(
            &p,
            &chunk.statement,
            &chunk.witness,
            chunk.admission.as_ref(),
        )?;
        let start = Instant::now();
        let receipt = verify(VerifyRequest::chunk_bytes(
            p.verifier(),
            &chunk.statement,
            &proof,
            Chunk::default(),
        ))?;
        let verify_s = start.elapsed().as_secs_f64();
        let header = inspect(&proof, p.verifier(), &chunk.statement)?;
        drop(span);
        emit(
            json!({"kind":"chunk","index":index,"role":role,"real_cycles":block_rows,"proof_s":proof_s,"verify_s":verify_s,"proof_bytes":proof.len(),"proof_sha3":digest(&proof),"log_K_ram":header.log_K_ram(),"family_exponents":header.exponents(),"stages":stages,"spans":spans.take(None)}),
        )?;
        receipts.push(receipt);
        chunks.push(ChunkProof {
            statement: chunk.statement,
            proof,
        });
    }
    let identity = Identity::new(options.configuration, ProgramMode::Committed, 1);
    let key_digest = p.verifier().snapshot_key_digest();
    let mut certificates = Vec::new();
    for (index, snapshot) in snapshots.into_iter().enumerate() {
        let left = &receipts[index];
        let right = &receipts[index + 1];
        let out = left.request_out().ok_or("missing output request")?;
        let input = right.request_in().ok_or("missing input request")?;
        let seals = [
            left.seal().ok_or("missing left seal")?,
            right.seal().ok_or("missing right seal")?,
        ];
        let context = SnapshotContext {
            identity,
            key_digest,
            cut: index as u32 + 1,
        };
        let start = Instant::now();
        let certificate = snapshot.prove_certificate(&context, out, input, &seals)?;
        let certificate_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        verify_certificate(&context, out, input, &seals, &certificate)?;
        let verify_s = start.elapsed().as_secs_f64();
        let bytes = certificate.to_bytes(out.snapshot.n())?;
        emit(
            json!({"kind":"certificate","cut":index+1,"n_c":out.snapshot.n(),"certificate_s":certificate_s,"verify_s":verify_s,"bytes":bytes.len(),"sha3":digest(&bytes)}),
        )?;
        certificates.push(certificate);
    }
    let start = Instant::now();
    compose(
        FlatDecoded::new(
            p.verifier(),
            &ExecutionStatement {
                statement,
                n_max: chunks.len() as u32,
            },
            &chunks,
            &certificates,
        ),
        NoObserver,
    )?;
    emit(json!({"kind":"join","seconds":start.elapsed().as_secs_f64(),"verified":true}))?;
    let (_, peak) = measurement.finish_with_peak();
    emit(json!({"kind":"memory","peak_requested_bytes":peak}))
}

// keep: (a) --guest straddle-mix requires rv64im_zicclsm at parse time and has deterministic output
#[cfg(test)]
#[test]
fn straddle_mix_requires_zicclsm_and_computes_expected_output() -> Result<(), BenchError> {
    for configuration in ["rv64im", "rv64i", "rv64i_zicclsm"] {
        let args = format!("--guest straddle-mix --configuration {configuration}")
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        assert!(Options::parse(args).is_err(), "{configuration}");
    }
    let parse = |count: u64, scale: u64| {
        let base = "--stream --guest straddle-mix --elf unused --configuration rv64im_zicclsm";
        let args = format!("{base} --count {count} --input-scale {scale}");
        Options::parse(args.split_whitespace().map(str::to_owned).collect())
    };
    let a = parse(21, 2)?;
    assert!(a.complete_staged());
    let expected = a.expected()?;
    assert_eq!(expected.len(), 32);
    assert_eq!(expected, parse(21, 2)?.expected()?);
    assert_ne!(expected, parse(22, 2)?.expected()?);
    Ok(())
}
