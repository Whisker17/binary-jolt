//! RV64I source-profile measurements; no proof construction or grinding occurs.
#![expect(non_snake_case, reason = "protocol geometry names")]

use binary_jolt_arith::CycleFacts;
use binary_jolt_arith::TraceExponent;
use binary_jolt_isa::SourceTraceRow;
use binary_jolt_prover::{plane::BinaryJoltWitness, prover::ProverPreprocessing};
use binary_jolt_trace::adapt;
use binary_jolt_tracer::{measure_source, SourceTracerBackend};
use binary_jolt_verifier::{
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
    whir::WhirBits,
};
use common::jolt_device::{JoltDevice, MemoryLayout};
use jolt_program::execution::{JoltProgram, TraceInputs, TraceOutput};
use jolt_riscv::RamAccess;
use rayon::{ThreadPool, ThreadPoolBuilder};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    error::Error, fmt::Write, hint::black_box, mem::size_of, result::Result as StdResult,
    time::Instant,
};

use super::production::ProductionWorkload;

type Result<T> = StdResult<T, Box<dyn Error + Send + Sync>>;

fn sha256(bytes: &[u8]) -> String {
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(digest, "{byte:02x}");
    }
    digest
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    ExecuteObserved,
    TraceLog,
    Serial,
    Parallel1,
    Parallel4,
    Parallel11,
    AdaptReplay,
}

impl Arm {
    pub const ALL: [Self; 7] = [
        Self::ExecuteObserved,
        Self::TraceLog,
        Self::Serial,
        Self::Parallel1,
        Self::Parallel4,
        Self::Parallel11,
        Self::AdaptReplay,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::ExecuteObserved => "execute-observed",
            Self::TraceLog => "trace-log",
            Self::Serial => "serial",
            Self::Parallel1 => "parallel-x1",
            Self::Parallel4 => "parallel-x4",
            Self::Parallel11 => "parallel-x11",
            Self::AdaptReplay => "adapt-replay",
        }
    }
    pub fn workers(self, replay_workers: usize) -> usize {
        match self {
            Self::Parallel4 => 4,
            Self::Parallel11 => 11,
            Self::AdaptReplay => replay_workers,
            _ => 1,
        }
    }
}

/// A benchmark-local bitmap, reset for each C-instruction chunk by clearing only
/// the bitmap words touched in that chunk. Records are (chunk, address, old word).
/// It intentionally measures architectural accesses only, without compulsory
/// protocol RAM-zero entries, checkpoints, encoding or DMA.
struct FirstTouches {
    bitmap: Vec<u64>,
    touched: Vec<usize>,
    records: Vec<[u64; 3]>,
    lowest: u64,
    chunk_rows: usize,
    instructions: usize,
    accesses: usize,
}

impl FirstTouches {
    fn new(workload: &ProductionWorkload, chunk_rows: usize, enabled: bool) -> Result<Self> {
        let layout = MemoryLayout::try_new(&workload.program.memory_config)?;
        let bitmap_words = if enabled {
            (1_usize << workload.log_K_ram).div_ceil(64)
        } else {
            0
        };
        Ok(Self {
            bitmap: vec![0; bitmap_words],
            touched: Vec::new(),
            records: Vec::new(),
            lowest: layout.get_lowest_address(),
            chunk_rows,
            instructions: 0,
            accesses: 0,
        })
    }
    fn access(&mut self, access: RamAccess) {
        if self.instructions.is_multiple_of(self.chunk_rows) {
            for word in self.touched.drain(..) {
                self.bitmap[word] = 0;
            }
        }
        let chunk = self.instructions / self.chunk_rows;
        self.instructions += 1;
        let (address, old) = match access {
            RamAccess::Read(read) => (read.address, read.value),
            RamAccess::Write(write) => (write.address, write.pre_value),
            RamAccess::NoOp => return,
        };
        self.accesses += 1;
        let index = ((address - self.lowest) / 8) as usize;
        let word = index / 64;
        let mask = 1_u64 << (index % 64);
        if self.bitmap[word] & mask == 0 {
            if self.bitmap[word] == 0 {
                self.touched.push(word);
            }
            self.bitmap[word] |= mask;
            self.records.push([chunk as u64, address, old]);
        }
    }
}

enum Artifact {
    ExecuteObserved(TraceOutput<()>),
    Rows(TraceOutput<Vec<SourceTraceRow>>),
    Replay {
        output: TraceOutput<Vec<SourceTraceRow>>,
        facts: Vec<CycleFacts>,
        witness: Box<BinaryJoltWitness>,
    },
}

impl Artifact {
    fn output(&self) -> (usize, &JoltDevice) {
        match self {
            Self::ExecuteObserved(output) => (output.dimensions.trace_length, &output.device),
            Self::Rows(output) | Self::Replay { output, .. } => {
                (output.dimensions.trace_length, &output.device)
            }
        }
    }
}

pub struct Runner {
    workload: ProductionWorkload,
    program: JoltProgram,
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    elf_sha256: String,
    input_sha256: String,
    geometry: String,
    chunk_rows: usize,
}

impl Runner {
    pub fn new(log_T: u8, geometry: &str, chunk_rows: usize, input: u64) -> Result<Self> {
        if chunk_rows == 0 {
            return Err("chunk rows must be nonzero".into());
        }
        let log_K = match geometry {
            "fixed20" => 20,
            "terminating" => log_T.saturating_sub(2).clamp(6, 20),
            _ => return Err("geometry must be fixed20 or terminating".into()),
        };
        let workload =
            ProductionWorkload::new(log_T, log_K, input).map_err(|error| error.to_string())?;
        let preprocessing = ProverPreprocessing::new(
            workload.program.bytecode.clone(),
            workload.program.image.clone(),
            MachineConfig {
                program: ProgramMode::Public,
                ..MachineConfig::default()
            },
            (),
            workload.program.entry_pc,
        )?;
        let statement = workload.statement()?;
        let elf_sha256 = sha256(&workload.elf);
        let input_sha256 = sha256(&workload.inputs);
        let program = JoltProgram::from_elf_bytes_with_profile(
            workload.elf.clone(),
            workload
                .program
                .bytecode
                .configuration()
                .source_profile()
                .base_isa(),
        );
        Ok(Self {
            workload,
            program,
            preprocessing,
            statement,
            elf_sha256,
            input_sha256,
            geometry: geometry.to_owned(),
            chunk_rows,
        })
    }

    pub fn sample(&self, arm: Arm, workers: usize, sample: usize) -> Result<Value> {
        let pool = ThreadPoolBuilder::new().num_threads(workers).build()?;
        self.sample_in_pool(arm, &pool, sample)
    }

    pub fn sample_in_pool(&self, arm: Arm, pool: &ThreadPool, sample: usize) -> Result<Value> {
        let inputs = TraceInputs::new(
            self.workload.inputs.clone(),
            Vec::new(),
            Vec::new(),
            self.workload.program.memory_config,
        );
        let mut first = FirstTouches::new(&self.workload, self.chunk_rows, arm == Arm::TraceLog)?;
        let backend = SourceTracerBackend::with_row_capacity(1 << 23);
        let program = &self.program;
        let bytecode = &self.workload.program.bytecode;
        let image = &self.workload.program.image;
        let entry_pc = self.workload.program.entry_pc;
        let statement = &self.statement;
        let preprocessing = &self.preprocessing;
        let started = Instant::now();
        let (result, measurements) = pool.install(|| {
            measure_source(|| -> Result<Artifact> {
                match arm {
                    Arm::ExecuteObserved => Ok(Artifact::ExecuteObserved(
                        backend.execute_observed(program, inputs, |_| {})?,
                    )),
                    Arm::TraceLog => Ok(Artifact::ExecuteObserved(backend.execute_observed(
                        program,
                        inputs,
                        |access| first.access(access),
                    )?)),
                    Arm::Serial => Ok(Artifact::Rows(backend.trace(program, inputs)?)),
                    Arm::Parallel1 | Arm::Parallel4 | Arm::Parallel11 => {
                        Ok(Artifact::Rows(backend.trace_parallel(program, inputs)?))
                    }
                    Arm::AdaptReplay => {
                        let output = backend.trace(program, inputs)?;
                        let execution = adapt(
                            bytecode,
                            image,
                            &statement.device.memory_layout,
                            entry_pc,
                            &output.trace,
                            &[],
                        )?;
                        let checked = CheckedInputs::of_statement(
                            preprocessing.verifier(),
                            statement,
                            TraceExponent::try_from(u64::from(execution.log_T())).unwrap(),
                            execution.log_K_ram,
                            execution.final_pc(),
                        )?;
                        let witness = BinaryJoltWitness::from_facts(
                            checked.layout().clone(),
                            preprocessing.shared_bytecode().clone(),
                            &execution.facts,
                            preprocessing.initial_ram(&checked),
                        )?;
                        witness.check_outputs(&checked)?;
                        Ok(Artifact::Replay {
                            output,
                            facts: execution.facts,
                            witness: Box::new(witness),
                        })
                    }
                }
            })
        });
        let wall_s = started.elapsed().as_secs_f64();
        let artifact = result?;
        let (n, device) = artifact.output();
        if n != self.workload.source_rows || *device != self.statement.device {
            return Err("source profile output/count differs from production workload".into());
        }
        let T = 1_usize << self.workload.log_T;
        let source_rows_capacity = match &artifact {
            Artifact::ExecuteObserved(_) => 0,
            Artifact::Rows(output) | Artifact::Replay { output, .. } => output.trace.capacity(),
        };
        let (facts_bytes, facts_capacity, canonical_rows) = match &artifact {
            Artifact::Replay { facts, witness, .. } => {
                if witness.cycle_count() != T {
                    return Err("replay padded count mismatch".into());
                }
                (
                    facts.len() * size_of::<CycleFacts>(),
                    facts.capacity(),
                    witness.cycle_count(),
                )
            }
            _ => (0, 0, 0),
        };
        let source_s = measurements
            .source_started
            .zip(measurements.source_done)
            .map(|(start, done)| done.duration_since(start).as_secs_f64())
            .ok_or("missing source stamps")?;
        let source_call_s = measurements
            .source_started
            .zip(measurements.source_call_done)
            .map(|(start, done)| done.duration_since(start).as_secs_f64())
            .ok_or("missing call stamps")?;
        let mut record = json!({"kind":"source_profile", "measurement_version":1, "version":1,
            "guest":"production-loop", "source_profile":"rv64i", "geometry":self.geometry,
            "caller_topology":"local_pool_worker",
            "elf_sha256":self.elf_sha256, "input_sha256":self.input_sha256,
            "log_t":self.workload.log_T, "log_k_ram":self.workload.log_K_ram,
            "n":n, "T":T, "arm":arm.name(), "workers":pool.current_num_threads(), "sample":sample,
            "wall_s":wall_s, "source_scheduler_s":source_s, "source_call_s":source_call_s,
            "rows_per_s":n as f64/wall_s, "ns_per_row":wall_s*1e9/n as f64,
            "padded_rows_per_s":T as f64/wall_s,
            "instruction_visits":measurements.instruction_visits,
            "emitted_source_rows":measurements.rows_emitted,
            "source_row_bytes_produced":measurements.source_row_bytes_produced});
        let counters = json!({"source_trace_api":match arm {
                Arm::ExecuteObserved | Arm::TraceLog => "row-free source execute_observed",
                Arm::Parallel1 | Arm::Parallel4 | Arm::Parallel11 => "SourceTracerBackend::trace_parallel (forced scheduler)",
                _ => "SourceTracerBackend::trace (materialized source rows)",
            },
            "source_row_size_bytes":size_of::<SourceTraceRow>(), "fact_size_bytes":size_of::<CycleFacts>(),
            "source_rows_capacity":source_rows_capacity,
            "source_rows_capacity_bytes":source_rows_capacity*size_of::<SourceTraceRow>(),
            "canonical_rows":canonical_rows, "facts_bytes_produced":facts_bytes,
            "facts_capacity":facts_capacity, "facts_capacity_bytes":facts_capacity*size_of::<CycleFacts>(),
            "host_to_device_bytes":0, "instruction_pass_equivalents":measurements.instruction_visits as f64/n as f64,
            "chunk_rows":self.chunk_rows, "memory_accesses":first.accesses,
            "first_touch_bitmap_bytes":first.bitmap.len()*size_of::<u64>(),
            "first_touch_bitmap_capacity_bytes":first.bitmap.capacity()*size_of::<u64>(),
            "first_touch_log_capacity_bytes":first.records.capacity()*size_of::<[u64;3]>(),
            "first_touch_reset_indices_capacity_bytes":first.touched.capacity()*size_of::<usize>(),
            "first_touch_head":first.records.iter().take(8).collect::<Vec<_>>(),
            "first_touch_records":first.records.len(), "first_touch_bytes":first.records.len()*size_of::<[u64;3]>(),
            "compulsory_ram_zero_records":false,
            "logging_scope":"bench-local architectural accesses, per chunk bitmap and old doublewords"});
        if let (Value::Object(fields), Value::Object(counters)) = (&mut record, counters) {
            fields.extend(counters);
        }
        let _ = black_box(&artifact);
        let _ = black_box(&first.records);
        Ok(record)
    }
}

#[expect(
    clippy::print_stdout,
    reason = "the measurement CLI emits JSONL records on stdout"
)]
pub fn run() -> Result<()> {
    let mut log_ts = vec![22, 25];
    let mut arms = Arm::ALL.to_vec();
    let mut samples = 3;
    let mut geometry = "fixed20".to_owned();
    let mut replay_workers = 12;
    let mut chunk_rows = 1024;
    let mut input = 7;
    let mut list = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--list-runs" {
            list = true;
            continue;
        }
        let value = args.next().ok_or("argument requires a value")?;
        match arg.as_str() {
            "--log-t" => {
                log_ts = value
                    .split(',')
                    .map(str::parse)
                    .collect::<StdResult<_, _>>()?;
            }
            "--arm" => {
                arms = value
                    .split(',')
                    .map(|name| {
                        Arm::ALL
                            .into_iter()
                            .find(|arm| arm.name() == name)
                            .ok_or_else(|| format!("unknown arm: {name}"))
                    })
                    .collect::<StdResult<_, _>>()?;
            }
            "--samples" => samples = value.parse()?,
            "--geometry" => geometry = value,
            "--threads" => replay_workers = value.parse()?,
            "--chunk-rows" => chunk_rows = value.parse()?,
            "--input" => input = value.parse()?,
            "--guest" if value == "production-loop" => {}
            _ => return Err(format!("unknown option/value {arg} {value}").into()),
        }
    }
    if samples == 0 || replay_workers == 0 || chunk_rows == 0 {
        return Err("counts must be nonzero".into());
    }
    for log_T in log_ts {
        if list {
            for arm in &arms {
                println!(
                    "{}",
                    json!({"kind":"source_profile_run", "guest":"production-loop",
                "geometry":geometry, "log_t":log_T, "arm":arm.name(), "workers":arm.workers(replay_workers),
                "samples":samples, "input":input, "chunk_rows":chunk_rows})
                );
            }
            continue;
        }
        let runner = Runner::new(log_T, &geometry, chunk_rows, input)?;
        for arm in &arms {
            let pool = ThreadPoolBuilder::new()
                .num_threads(arm.workers(replay_workers))
                .build()?;
            for sample in 0..samples {
                println!("{}", runner.sample_in_pool(*arm, &pool, sample)?);
            }
        }
    }
    Ok(())
}
