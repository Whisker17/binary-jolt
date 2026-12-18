//! Measure a segment scout on an ELF from the repository root.
//!
//! ```sh
//! cargo build --locked --profile gpu-bench -p binary-jolt-prover --features test-utils --example segment_scout
//! "${CARGO_TARGET_DIR:-target}/gpu-bench/examples/segment_scout" ELF --producer native --log-t 23 --profile-mask 51 --jeth INPUT.bin
//! ```
//!
//! Use `--jeth` with the unframed block input and a jeth ELF linked for the
//! Ethereum block memory layout. Use profile mask 63 for the scoped release
//! ELF. For other guests, pass `--input FILE` to supply raw public input.
//! Use `--public-memory INPUT,OUTPUT,STACK,HEAP` to match a public-input ELF's
//! configured byte limits without advice.
//! Add `--digest` to compare the segment output of two runs.
//! Add `--trace PATH` to write a Chrome trace with the `trace.scout` spans.
//! Add `--lock-command PATH` to acquire the benchmark lock after native compilation.
//! The command must accept `--wait-quiet -- COMMAND` and run COMMAND while it holds the lock.
//! Native compilation defaults to `-O1` with shared RAM access code and tunes
//! for the host CPU by default on arm64. Use `--native-tuning` to override this.
//! Pass `--hot-pcs PATH` with one decimal guest PC per line from an earlier
//! profile to inline RAM accesses in those regions at the selected optimization
//! level while compiling the other regions at `-O1`.
//! The example writes one JSON object to stdout. It times execution after
//! loading the program and closes each measurement chunk at the first segment
//! boundary at or after 2^log_t rows, or at the end of execution.

use std::{
    error::Error,
    ffi::OsString,
    fs::{self, File},
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};

use binary_jolt_arith::Configuration;
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::continuation::RecordBudget;
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{
    segment::{Scout, Segment},
    transpile::{NativeSegmentOptimization, NativeSegmentOptions, NativeSegmentProgram},
    BinaryJoltProgram, SourceTracerBackend,
};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_program::execution::{JoltProgram, TraceInputs};
use serde::Serialize;
use thiserror::Error;
use tracing::Level;
use tracing_chrome::ChromeLayerBuilder;
use tracing_subscriber::{filter::Targets, layer::SubscriberExt, Layer, Registry};

#[path = "segment_scout/digest.rs"]
mod digest;
#[path = "segment_scout/lock.rs"]
mod lock;

use digest::ScoutDigest;
use lock::BenchLock;

use binary_jolt_recursion::ethblock_memory;
use ethblock_memory::ETHEREUM_BLOCK_MEMORY;

const USAGE: &str = "segment_scout ELF --log-t N [--producer interpreter|native] \
    [--profile-mask MASK] [--input FILE | --jeth JEF] [--trace PATH] [--digest] \
    [--public-memory INPUT,OUTPUT,STACK,HEAP] [--optimization O1|O2|O3] \
    [--native-tuning true|false] [--hot-pcs PATH] [--lock-command PATH]";

#[derive(Debug, Error)]
enum MeasurementError {
    #[error("{USAGE}")]
    Usage,
    #[error("log T {0} does not fit a u64 row count")]
    LogT(u32),
    #[error("invalid profile mask {0}")]
    Profile(u16),
    #[error("scout row or tape count overflow")]
    Counter,
    #[error("guest halted with ebreak")]
    GuestPanic,
}

enum Input {
    Public(PathBuf),
    Jeth(PathBuf),
}

#[derive(Clone, Copy, Default, Serialize)]
#[serde(rename_all = "snake_case")]
enum Producer {
    #[default]
    Interpreter,
    Native,
}

struct Options {
    elf: PathBuf,
    target_rows: u64,
    configuration: Configuration,
    input: Option<Input>,
    public_memory: Option<MemoryConfig>,
    trace: Option<PathBuf>,
    producer: Producer,
    digest: bool,
    native: NativeSegmentOptions<'static>,
    hot_pcs: Option<PathBuf>,
    lock_command: Option<PathBuf>,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, Box<dyn Error>> {
        let elf = args.next().ok_or(MeasurementError::Usage)?.into();
        let mut log_t = None;
        let mut configuration = Configuration::RV64I;
        let mut input = None;
        let mut public_memory = None;
        let mut trace = None;
        let mut producer = Producer::default();
        let mut digest = false;
        let mut native = NativeSegmentOptions::default();
        let mut hot_pcs = None;
        let mut lock_command = None;
        while let Some(flag) = args.next() {
            if flag == "--digest" {
                digest = true;
                continue;
            }
            let value = args.next().ok_or(MeasurementError::Usage)?;
            match flag.to_str() {
                Some("--log-t") => {
                    log_t = Some(value.to_str().ok_or(MeasurementError::Usage)?.parse()?);
                }
                Some("--profile-mask") => {
                    let mask = value.to_str().ok_or(MeasurementError::Usage)?.parse()?;
                    configuration =
                        Configuration::from_mask(mask).ok_or(MeasurementError::Profile(mask))?;
                }
                Some("--input") if input.is_none() => input = Some(Input::Public(value.into())),
                Some("--jeth") if input.is_none() => input = Some(Input::Jeth(value.into())),
                Some("--public-memory") if public_memory.is_none() => {
                    let mut sizes = value.to_str().ok_or(MeasurementError::Usage)?.split(',');
                    let mut size = || {
                        sizes
                            .next()
                            .ok_or(MeasurementError::Usage)?
                            .parse::<u64>()
                            .map_err(|_| MeasurementError::Usage)
                    };
                    public_memory = Some(MemoryConfig {
                        max_input_size: size()?,
                        max_output_size: size()?,
                        max_trusted_advice_size: 0,
                        max_untrusted_advice_size: 0,
                        stack_size: size()?,
                        heap_size: size()?,
                        program_size: None,
                    });
                    if sizes.next().is_some() {
                        return Err(MeasurementError::Usage.into());
                    }
                }
                Some("--trace") => trace = Some(value.into()),
                Some("--lock-command") => lock_command = Some(value.into()),
                Some("--hot-pcs") => hot_pcs = Some(value.into()),
                Some("--producer") => {
                    producer = match value.to_str() {
                        Some("interpreter") => Producer::Interpreter,
                        Some("native") => Producer::Native,
                        _ => return Err(MeasurementError::Usage.into()),
                    };
                }
                Some("--optimization") => {
                    native.optimization = match value.to_str() {
                        Some("O1") => NativeSegmentOptimization::O1,
                        Some("O2") => NativeSegmentOptimization::O2,
                        Some("O3") => NativeSegmentOptimization::O3,
                        _ => return Err(MeasurementError::Usage.into()),
                    };
                }
                Some("--native-tuning") => {
                    native.native_tuning =
                        value.to_str().ok_or(MeasurementError::Usage)?.parse()?;
                }
                _ => return Err(MeasurementError::Usage.into()),
            }
        }
        let log_t = log_t.ok_or(MeasurementError::Usage)?;
        if public_memory.is_some() && matches!(input, Some(Input::Jeth(_))) {
            return Err(MeasurementError::Usage.into());
        }
        let target_rows = 1_u64
            .checked_shl(log_t)
            .ok_or(MeasurementError::LogT(log_t))?;
        Ok(Self {
            elf,
            target_rows,
            configuration,
            input,
            public_memory,
            trace,
            producer,
            digest,
            native,
            hot_pcs,
            lock_command,
        })
    }
}

#[derive(Default, Serialize)]
struct Chunk {
    rows: u64,
    tape_words: u64,
    dirty_pages: usize,
}

impl Chunk {
    fn words_per_row(&self) -> f64 {
        self.tape_words as f64 / self.rows as f64
    }
}

#[derive(Default)]
struct Measurement {
    elapsed: Duration,
    chunks: Vec<Chunk>,
    digest: Option<ScoutDigest>,
    segments: Vec<Segment>,
}

impl Measurement {
    fn run(mut scout: Scout, target_rows: u64, digest: bool) -> Result<Self, Box<dyn Error>> {
        let _span = tracing::info_span!("trace.scout").entered();
        let mut measurement = Self {
            digest: digest.then(ScoutDigest::default),
            ..Self::default()
        };
        let mut start = Instant::now();
        let mut chunk = Chunk::default();
        while let Some(segment) = scout.next_segment()? {
            chunk.rows = chunk
                .rows
                .checked_add(segment.census.rows)
                .ok_or(MeasurementError::Counter)?;
            chunk.tape_words = chunk
                .tape_words
                .checked_add(segment.census.tape_words)
                .ok_or(MeasurementError::Counter)?;
            if digest {
                measurement.segments.push(segment);
            }
            if chunk.rows >= target_rows {
                measurement.finish_chunk(&mut scout, std::mem::take(&mut chunk), start);
                scout.clear_data();
                start = Instant::now();
            }
        }
        if chunk.rows == 0 {
            measurement.elapsed += start.elapsed();
            if measurement.chunks.is_empty() {
                if let Some(digest) = &mut measurement.digest {
                    digest.chunk(scout.data(), &[], &[]);
                }
            }
        } else {
            measurement.finish_chunk(&mut scout, chunk, start);
        }
        if scout.panicked() {
            return Err(MeasurementError::GuestPanic.into());
        }
        Ok(measurement)
    }

    fn finish_chunk(&mut self, scout: &mut Scout, mut chunk: Chunk, start: Instant) {
        let dirty_pages = scout.take_dirty_pages();
        chunk.dirty_pages = dirty_pages.len();
        self.chunks.push(chunk);
        self.elapsed += start.elapsed();
        if let Some(digest) = &mut self.digest {
            digest.chunk(scout.data(), &self.segments, &dirty_pages);
            self.segments.clear();
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args_os().skip(1))?;
    let _guard = if let Some(path) = options.trace {
        let (chrome, guard) = ChromeLayerBuilder::new()
            .writer(File::create(path)?)
            .build();
        let filter = Targets::new().with_target(module_path!(), Level::INFO);
        tracing::subscriber::set_global_default(
            Registry::default().with(chrome.with_filter(filter)),
        )?;
        Some(guard)
    } else {
        None
    };

    let (input, advice, memory, decode) = match options.input {
        Some(Input::Jeth(path)) => (
            Vec::new(),
            postcard::to_stdvec(&fs::read(path)?)?,
            ETHEREUM_BLOCK_MEMORY,
            DecodeMode::DataHoles,
        ),
        Some(Input::Public(path)) => (
            fs::read(path)?,
            Vec::new(),
            options.public_memory.unwrap_or_default(),
            DecodeMode::Strict,
        ),
        None => (
            Vec::new(),
            Vec::new(),
            options.public_memory.unwrap_or_default(),
            DecodeMode::Strict,
        ),
    };
    let elf = fs::read(options.elf)?;
    let program = preprocess_with_configuration(&elf, memory, decode, options.configuration)?;
    let memory = program.memory_config;
    let protected_words = (!advice.is_empty())
        .then(|| program.admit_advice_elf(&elf))
        .transpose()?;
    let rows = program.bytecode.rows();
    let domains = RecordBudget::unlimited(rows, options.configuration.xbigint())?
        .scout_record_domains(rows)?;
    let inputs = TraceInputs::new(input, advice, Vec::new(), memory);
    let profile = options.configuration.source_profile();
    let native_source;
    let native_program;
    let (scout, compile_timings) = match options.producer {
        Producer::Interpreter => {
            let source = JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa());
            let mut backend = SourceTracerBackend::for_bytecode(&program.bytecode, decode)
                .with_program_end_limit(MemoryLayout::try_new(&memory)?.stack_end);
            if let Some(words) = protected_words {
                backend = backend.with_protected_words(words);
            }
            let scout = backend.start_scout(&source, inputs, domains)?;
            (scout, None)
        }
        Producer::Native => {
            native_source = BinaryJoltProgram::from_elf_bytes_with_profile(elf, profile);
            let optimization = match options.native.optimization {
                NativeSegmentOptimization::O1 => "O1",
                NativeSegmentOptimization::O2 => "O2",
                NativeSegmentOptimization::O3 => "O3",
            };
            let native_tuning = options.native.native_tuning;
            let hot_pcs = options
                .hot_pcs
                .map(fs::read_to_string)
                .transpose()?
                .as_deref()
                .unwrap_or_default()
                .split_whitespace()
                .map(str::parse::<u64>)
                .collect::<Result<Vec<_>, _>>()?;
            native_program = NativeSegmentProgram::compile(
                &native_source,
                decode,
                &program.bytecode,
                protected_words,
                &domains,
                NativeSegmentOptions {
                    hot_pcs: &hot_pcs,
                    ..options.native
                },
            )?;
            let timings = native_program.timings();
            let scout = native_program.start(inputs)?;
            let compile_timings = serde_json::json!({
                "optimization": optimization,
                "native_tuning": native_tuning,
                "hot_pcs": hot_pcs.len(),
                "generate_seconds": timings.generate.as_secs_f64(),
                "clang_seconds": timings.compile.as_secs_f64(),
                "load_seconds": timings.load.as_secs_f64(),
            });
            (scout, Some(compile_timings))
        }
    };
    let Measurement {
        elapsed,
        chunks,
        digest,
        ..
    } = {
        let _lock = options
            .lock_command
            .as_deref()
            .map(BenchLock::acquire)
            .transpose()?;
        Measurement::run(scout, options.target_rows, options.digest)?
    };
    let seconds = elapsed.as_secs_f64();
    let (rows, tape_words) = chunks
        .iter()
        .try_fold((0_u64, 0_u64), |(rows, words), chunk| {
            Some((
                rows.checked_add(chunk.rows)?,
                words.checked_add(chunk.tape_words)?,
            ))
        })
        .ok_or(MeasurementError::Counter)?;
    let peak = chunks.iter().map(Chunk::words_per_row).fold(0.0, f64::max);
    let peak_tape_words = chunks
        .iter()
        .map(|chunk| chunk.tape_words)
        .max()
        .unwrap_or(0);
    let mean = if rows == 0 {
        0.0
    } else {
        tape_words as f64 / rows as f64
    };
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer_pretty(
        &mut stdout,
        &serde_json::json!({
            "producer": options.producer,
            "compile": compile_timings,
            "segment_sha256": digest.map(ScoutDigest::finish),
            "target_rows_per_chunk": options.target_rows,
            "profile_mask": options.configuration.mask(),
            "rows": rows,
            "scout_seconds": seconds,
            "rows_per_second": rows as f64 / seconds,
            "tape_words_per_row_mean": mean,
            "tape_words_per_row_peak": peak,
            "peak_tape_words": peak_tape_words,
            "chunks": chunks,
        }),
    )?;
    writeln!(stdout)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{MeasurementError, Options};
    use std::ffi::OsString;

    // keep: (c) all byte-sized trace exponents fit exactly or return the geometry error
    #[test]
    fn log_t_has_a_checked_row_count() {
        for exponent in 0..=u8::MAX {
            let args = [
                OsString::from("guest.elf"),
                OsString::from("--log-t"),
                exponent.to_string().into(),
            ];
            match Options::parse(args.into_iter()) {
                Ok(options) => {
                    assert!(u32::from(exponent) < u64::BITS);
                    assert_eq!(
                        u128::from(options.target_rows),
                        2_u128.pow(u32::from(exponent))
                    );
                }
                Err(error) => assert!(matches!(
                    error.downcast_ref(),
                    Some(MeasurementError::LogT(value))
                        if *value == u32::from(exponent) && *value >= u64::BITS
                )),
            }
        }
    }
}
