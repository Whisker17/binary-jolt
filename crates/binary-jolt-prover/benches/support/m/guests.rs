//! Compiled integer workloads and a streaming census of executed, decoded instructions.

#[path = "../../guests/mext/algorithms.rs"]
mod algorithms;

use super::{BenchError, Run};
use binary_jolt_arith::bytecode::Mode;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::{decode_elf_with_mode, DecodeMode};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{SourceChunk, SourceChunkSink, SourceTracerBackend};
use common::jolt_device::MemoryConfig;
use jolt_program::execution::{ExecutionDimensions, JoltProgram, TraceInputs};
use jolt_riscv::SourceInstructionKind as Kind;
use rayon::ThreadPoolBuilder;
use serde_json::json;
use std::{collections::BTreeMap, io::Error as IoError};

pub const NAMES: [&str; 5] = [
    "m-modmul256",
    "m-matrix-mul",
    "m-hash-probe",
    "m-base-convert",
    "m-sha256-chain",
];
const SEED: u64 = 0xd1b5_4a32_d192_ed03;
const M_KINDS: [(&str, Kind); 13] = [
    ("MUL", Kind::MUL),
    ("MULH", Kind::MULH),
    ("MULHSU", Kind::MULHSU),
    ("MULHU", Kind::MULHU),
    ("DIV", Kind::DIV),
    ("DIVU", Kind::DIVU),
    ("REM", Kind::REM),
    ("REMU", Kind::REMU),
    ("MULW", Kind::MULW),
    ("DIVW", Kind::DIVW),
    ("DIVUW", Kind::DIVUW),
    ("REMW", Kind::REMW),
    ("REMUW", Kind::REMUW),
];

pub fn run(index: usize, iterations: u32) -> Result<Run, BenchError> {
    let name = NAMES.get(index).ok_or("unknown compiled guest")?;
    let output = algorithms::run(name.trim_start_matches("m-"), u64::from(iterations), SEED)
        .ok_or("unknown compiled algorithm")?;
    Ok(Run {
        // --elf is mandatory for compiled guests; do not silently select a stale artifact.
        elf: Vec::new(),
        config: config(),
        input: [u64::from(iterations), SEED]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect(),
        output: Some(output.into_iter().flat_map(u64::to_le_bytes).collect()),
    })
}

fn config() -> MemoryConfig {
    MemoryConfig {
        max_input_size: 16,
        max_output_size: 32,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65_536,
        heap_size: 4096,
        program_size: None,
    }
}

struct Census {
    kinds: Vec<Kind>,
    counts: BTreeMap<String, u64>,
    cycles: usize,
    direct: u64,
    general: u64,
}

impl SourceChunkSink for Census {
    type Output = Self;
    type Error = IoError;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), IoError> {
        if chunk.first_cycle != self.cycles {
            return Err(IoError::other("nonconsecutive decoded trace"));
        }
        for row in chunk.rows {
            let kind = *self
                .kinds
                .get(row.instruction_index() as usize)
                .ok_or_else(|| IoError::other("trace instruction index outside decoded ELF"))?;
            match Mode::for_source(kind) {
                Some(Mode::Mul(opcode)) if opcode.direct() => self.direct += 1,
                Some(Mode::Mul(_)) => self.general += 1,
                _ => {}
            }
            if let Some((name, _)) = M_KINDS.iter().find(|(_, candidate)| *candidate == kind) {
                *self.counts.entry((*name).to_owned()).or_default() += 1;
            }
            self.cycles += 1;
        }
        Ok(())
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<Self, IoError> {
        if self.cycles != dimensions.trace_length
            || self.counts.values().sum::<u64>() != self.direct + self.general
        {
            return Err(IoError::other("decoded census and tracer length differ"));
        }
        Ok(self)
    }
}

#[expect(
    clippy::print_stdout,
    reason = "the census emits one machine-readable JSON object"
)]
pub fn census() -> Result<(), BenchError> {
    let mut args = std::env::args().skip(2);
    let name = args.next().ok_or("expected compiled guest name")?;
    let path = args.next().ok_or("expected ELF path")?;
    let iterations = args.next().ok_or("expected iterations")?.parse()?;
    let threads = args.next().map_or(Ok(2), |arg| arg.parse::<usize>())?;
    if args.next().is_some() || threads == 0 || threads > 2 {
        return Err("census accepts at most two threads".into());
    }
    let index = NAMES
        .iter()
        .position(|&n| n == name)
        .ok_or("unknown guest")?;
    let mut run = run(index, iterations)?;
    run.elf = std::fs::read(&path)?;
    let configuration = Configuration::RV64I.with(Addon::M);
    let profile = configuration.source_profile();
    let decoded = decode_elf_with_mode(&run.elf, &profile, DecodeMode::Strict)?;
    let kinds = decoded.instructions.iter().map(|i| i.kind()).collect();
    let counts = M_KINDS
        .into_iter()
        .map(|(name, _)| (name.to_owned(), 0))
        .collect();
    let program =
        preprocess_with_configuration(&run.elf, run.config, DecodeMode::Strict, configuration)?;
    let source = JoltProgram::from_elf_bytes_with_profile(run.elf, profile.base_isa());
    let traced = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?
        .install(|| {
            SourceTracerBackend::default()
                .with_decode_mode(DecodeMode::Strict)
                .with_profile(profile)
                .trace_into(
                    &source,
                    TraceInputs::new(run.input, Vec::new(), Vec::new(), program.memory_config),
                    Census {
                        kinds,
                        counts,
                        cycles: 0,
                        direct: 0,
                        general: 0,
                    },
                )
        })?;
    if traced.device.panic || Some(traced.device.outputs) != run.output {
        return Err("compiled guest output differs from native output".into());
    }
    let census = traced.trace;
    let percentages: BTreeMap<_, _> = census
        .counts
        .iter()
        .map(|(name, &n)| (name, 100.0 * n as f64 / census.cycles as f64))
        .collect();
    println!(
        "{}",
        json!({
            "guest": name, "elf": path, "iterations": iterations, "seed": SEED,
            "cycles": census.cycles, "log_T": census.cycles.max(2).next_power_of_two().ilog2(),
            "counts": census.counts, "percentages": percentages,
            "direct_live_records": census.direct, "general_live_records": census.general,
            "output_checked": true,
        })
    );
    Ok(())
}
