//! Streaming block census without proof preprocessing or admission.

use super::BenchError;
use crate::ethblock_config::{block_memory, SOURCE_BATCH};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{bytecode::Mode, Addon, Bytecode, Configuration, CycleFacts, Variant};
use binary_jolt_isa::{
    decode_elf_with_mode, DecodeMode, KeccakCall, PortCall, PortCounts, PortCycle,
};
use binary_jolt_trace::{
    preprocess_with_configuration, trace_source_into, FactEmissionError,
    IncrementalMemoryCallAdapter, MemoryCallBatch,
};
use binary_jolt_tracer::{SourceChunk, SourceChunkSink};
use common::jolt_device::MemoryLayout;
use jolt_program::execution::{ExecutionDimensions, TraceInputs, TraceOutput};
use jolt_riscv::SourceInstruction;
use libc::{rusage, RUSAGE_SELF};
use rayon::ThreadPoolBuilder;
use serde_json::{json, Value};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, VecDeque},
    io::Error as IoError,
    mem::MaybeUninit,
    num::NonZeroUsize,
    sync::Mutex,
    time::Instant,
};

mod diagnostics;
mod fixture;
pub(super) mod precompiles;
use diagnostics::{CutPlanner, SourceInventory};

const GAP_LOG_T: [u32; 4] = [20, 22, 24, 26];

#[derive(Clone, Copy)]
struct CallMarker {
    source_cycle: usize,
    flavour: KeccakCall,
    m_prefix: u64,
}

#[derive(Default)]
struct CallMarkers {
    pending: VecDeque<CallMarker>,
    last_source_cycle: Option<usize>,
    produced: usize,
    consumed: usize,
    peak_pending: usize,
}

impl CallMarkers {
    fn push(&mut self, marker: CallMarker) -> Result<(), IoError> {
        if self
            .last_source_cycle
            .is_some_and(|last| last >= marker.source_cycle)
        {
            return Err(IoError::other(
                "source call markers are not consecutive in execution order",
            ));
        }
        self.last_source_cycle = Some(marker.source_cycle);
        self.pending.push_back(marker);
        self.produced += 1;
        self.peak_pending = self.peak_pending.max(self.pending.len());
        Ok(())
    }

    fn take(&mut self, flavour: KeccakCall) -> Result<CallMarker, IoError> {
        let marker = self
            .pending
            .pop_front()
            .ok_or_else(|| IoError::other("adapted call has no source marker"))?;
        if marker.flavour != flavour {
            return Err(IoError::other("source and adapted call markers differ"));
        }
        self.consumed += 1;
        Ok(marker)
    }

    fn check_empty(&self) -> Result<(), IoError> {
        if self.pending.is_empty() {
            Ok(())
        } else {
            Err(IoError::other(
                "source call markers remain after an adapted batch",
            ))
        }
    }
}

#[derive(Clone, Copy)]
struct Gap {
    start: usize,
    end: usize,
    m_upper: u64,
}

impl Gap {
    fn len(self) -> usize {
        self.end - self.start
    }

    fn length_order(left: &Self, right: &Self) -> Ordering {
        right
            .len()
            .cmp(&left.len())
            .then(left.start.cmp(&right.start))
    }

    fn density_order(left: &Self, right: &Self) -> Ordering {
        let lhs = u128::from(left.m_upper) * right.len() as u128;
        let rhs = u128::from(right.m_upper) * left.len() as u128;
        rhs.cmp(&lhs)
            .then(right.m_upper.cmp(&left.m_upper))
            .then(left.start.cmp(&right.start))
    }

    fn retain(
        self,
        gaps: &mut Vec<Self>,
        limit: usize,
        compare: impl Fn(&Self, &Self) -> Ordering,
    ) {
        if gaps.len() == limit
            && gaps
                .last()
                .is_some_and(|worst| compare(&self, worst) != Ordering::Less)
        {
            return;
        }
        gaps.push(self);
        gaps.sort_unstable_by(compare);
        gaps.truncate(limit);
    }

    fn summary(self) -> Value {
        let windows: Vec<_> = GAP_LOG_T
            .into_iter()
            .filter_map(|log_t| {
                let cycles = 1usize << log_t;
                let first = self.start.div_ceil(cycles);
                let end = self.end / cycles;
                (first < end).then(|| {
                    json!({
                        "log_T":log_t, "first_nominal_index":first,
                        "last_nominal_index":end - 1,
                        "middle_nominal_index":first + (end - first - 1) / 2,
                    })
                })
            })
            .collect();
        json!({"start":self.start,"end_exclusive":self.end,"cycles":self.len(),
            "m_records_upper_bound":self.m_upper,
            "m_density_upper_bound":self.m_upper as f64 / self.len() as f64,
            "nominal_windows":windows})
    }
}

#[derive(Default)]
struct CoveredCall {
    excluded_end: usize,
    m_before_call: u64,
}

#[derive(Default)]
struct KeccakGaps {
    previous: CoveredCall,
    longest: Vec<Gap>,
    densest: [Vec<Gap>; GAP_LOG_T.len()],
    zero_m: [Vec<Gap>; GAP_LOG_T.len()],
}

impl KeccakGaps {
    fn retain(&mut self, end: usize, m_prefix: u64) -> Result<(), IoError> {
        let m_upper = m_prefix
            .checked_sub(self.previous.m_before_call)
            .ok_or_else(|| IoError::other("call M prefixes are not in execution order"))?;
        if end <= self.previous.excluded_end {
            return Ok(());
        }
        let gap = Gap {
            start: self.previous.excluded_end,
            end,
            m_upper,
        };
        gap.retain(&mut self.longest, 32, Gap::length_order);
        for ((log_t, eligible), zero_m) in GAP_LOG_T
            .into_iter()
            .zip(&mut self.densest)
            .zip(&mut self.zero_m)
        {
            let cycles = 1usize << log_t;
            if gap.start.div_ceil(cycles) < gap.end / cycles {
                gap.retain(eligible, 4, Gap::density_order);
                if gap.m_upper == 0 {
                    gap.retain(zero_m, 4, Gap::length_order);
                }
            }
        }
        Ok(())
    }

    fn observe(&mut self, cycle: usize, marker: CallMarker) -> Result<(), IoError> {
        self.retain(cycle, marker.m_prefix)?;
        self.previous = CoveredCall {
            excluded_end: cycle.saturating_add(1),
            m_before_call: marker.m_prefix,
        };
        Ok(())
    }

    fn finish(&mut self, cycles: usize, m_total: u64) -> Result<(), IoError> {
        self.retain(cycles, m_total)
    }

    fn summary(&self) -> Value {
        json!({
            "coordinates":"global adapted cycles, half-open intervals",
            "scope":"candidate intervals between scalar Keccak port calls",
            "m_scope":"M prefix difference between source call anchors",
            "chunk_indices":"nominal power-of-two windows; validate actual cut and M density with selected sampler",
            "retained_gap_limit":32,
            "longest":self.longest.iter().copied().map(Gap::summary).collect::<Vec<_>>(),
            "densest_eligible":GAP_LOG_T.into_iter().zip(&self.densest).map(|(log_t, gaps)| {
                json!({"minimum_log_T":log_t,"retained_gap_limit":4,
                    "gaps":gaps.iter().copied().map(Gap::summary).collect::<Vec<_>>()})
            }).collect::<Vec<_>>(),
            "zero_m_eligible":GAP_LOG_T.into_iter().zip(&self.zero_m).map(|(log_t, gaps)| {
                json!({"minimum_log_T":log_t,"retained_gap_limit":4,
                    "gaps":gaps.iter().copied().map(Gap::summary).collect::<Vec<_>>()})
            }).collect::<Vec<_>>(),
        })
    }
}

struct Instruction {
    source_m: Option<MOpcode>,
    live_m: Option<(MOpcode, Mode)>,
    access: Option<(u8, u64)>,
}

impl Instruction {
    fn new(instruction: &SourceInstruction, bytecode: &Bytecode) -> Result<Self, IoError> {
        let row = bytecode
            .index_of_pc(instruction.row().address as u64)
            .and_then(|index| bytecode.rows().get(index))
            .ok_or_else(|| IoError::other("source instruction has no lowered bytecode row"))?;
        Ok(Self {
            source_m: Mode::for_source(instruction.kind()).and_then(MOpcode::from_mode),
            live_m: row
                .mode
                .and_then(|mode| MOpcode::from_mode(mode).map(|opcode| (opcode, mode))),
            access: row
                .variant
                .and_then(Variant::access)
                .map(|access| (access.width, instruction.row().operands.imm as u64)),
        })
    }
}

#[derive(Default)]
struct MCounts {
    source: [u64; MOpcode::ALL.len()],
    live: [u64; MOpcode::ALL.len()],
    direct: u64,
    general: u64,
}

impl MCounts {
    fn observe(&mut self, instruction: &Instruction) {
        if let Some(opcode) = instruction.source_m {
            self.source[opcode as usize] += 1;
        }
        if let Some((opcode, mode)) = instruction.live_m {
            self.live[opcode as usize] += 1;
            match mode {
                Mode::Mul(opcode) if opcode.direct() => self.direct += 1,
                Mode::Mul(_) => self.general += 1,
                _ => {}
            }
        }
    }

    fn live_records(&self) -> u64 {
        self.direct + self.general
    }

    fn inventory(counts: &[u64; MOpcode::ALL.len()]) -> BTreeMap<String, u64> {
        MOpcode::ALL
            .into_iter()
            .zip(counts)
            .map(|(opcode, &count)| (format!("{opcode:?}"), count))
            .collect()
    }
}

struct Census<'a, F, const DIAGNOSTICS: bool> {
    adapter: IncrementalMemoryCallAdapter<'a, F, IoError>,
    markers: &'a Mutex<CallMarkers>,
    instructions: Vec<Instruction>,
    inventory: Option<SourceInventory>,
    m: MCounts,
    source_rows: usize,
    unaligned: u64,
    straddles: u64,
    calls: [u64; 4],
    started: Instant,
    next_progress: usize,
}

impl<F, const DIAGNOSTICS: bool> SourceChunkSink for Census<'_, F, DIAGNOSTICS>
where
    F: FnMut(MemoryCallBatch<'_>) -> Result<(), FactEmissionError<IoError>>,
{
    type Output = Self;
    type Error = IoError;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), IoError> {
        self.push_with_ports(chunk, Vec::new(), PortCounts::default())
    }

    #[expect(
        clippy::print_stderr,
        reason = "long block traces report bounded progress"
    )]
    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        mut ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), IoError> {
        if chunk.first_cycle != self.source_rows {
            return Err(IoError::other("nonconsecutive block source trace"));
        }
        let mut markers = self
            .markers
            .lock()
            .map_err(|_| IoError::other("call marker lock poisoned"))?;
        markers.check_empty()?;
        let mut calls = ports.iter().peekable();
        for (offset, row) in chunk.rows.iter().enumerate() {
            let cycle = chunk.first_cycle + offset;
            if calls.peek().is_some_and(|call| call.cycle < cycle) {
                return Err(IoError::other("source call anchor has no source row"));
            }
            if let Some(PortCycle {
                call: PortCall::Keccak(flavour),
                ..
            }) = calls.next_if(|call| call.cycle == cycle)
            {
                markers.push(CallMarker {
                    source_cycle: cycle,
                    flavour: *flavour,
                    m_prefix: self.m.live_records(),
                })?;
                self.calls[flavour.index()] += 1;
            }
            let instruction = self
                .instructions
                .get(row.instruction_index() as usize)
                .ok_or_else(|| IoError::other("source instruction index outside ELF"))?;
            if DIAGNOSTICS {
                self.inventory
                    .as_mut()
                    .ok_or_else(|| IoError::other("missing source inventory"))?
                    .observe(row)?;
            }
            self.m.observe(instruction);
            if let Some((width, immediate)) = instruction.access {
                self.unaligned += u64::from(
                    !row.rs1_value()
                        .wrapping_add(immediate)
                        .is_multiple_of(u64::from(width)),
                );
            }
        }
        if calls.next().is_some() {
            return Err(IoError::other("source call anchor lies beyond its chunk"));
        }
        drop(markers);
        self.source_rows += chunk.rows.len();
        self.straddles += chunk.second_words.len() as u64;
        if self.source_rows >= self.next_progress {
            eprintln!(
                "ethblock_census: source_expanded_cycles={} elapsed_s={:.3}",
                self.source_rows,
                self.started.elapsed().as_secs_f64(),
            );
            self.next_progress = ((self.source_rows >> 24) + 1) << 24;
        }
        self.adapter
            .push_with_ports(&chunk, &mut ports)
            .map_err(IoError::other)?;
        self.markers
            .lock()
            .map_err(|_| IoError::other("call marker lock poisoned"))?
            .check_empty()
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<Self, IoError> {
        if self.source_rows != dimensions.trace_length {
            return Err(IoError::other("source census and trace length differ"));
        }
        Ok(self)
    }
}

struct CensusOptions {
    elf_path: String,
    input_path: String,
    output_path: String,
    threads: Option<NonZeroUsize>,
    trusted_advice: bool,
    fixture_diagnostics: bool,
}

impl CensusOptions {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, BenchError> {
        let mut paths = Vec::with_capacity(3);
        let mut threads = None;
        let mut trusted_advice = false;
        let mut fixture_diagnostics = false;
        while let Some(arg) = args.next() {
            if arg == "--trusted-advice" {
                if trusted_advice {
                    return Err("--trusted-advice may be specified only once".into());
                }
                trusted_advice = true;
            } else if arg == "--fixture-diagnostics" {
                if fixture_diagnostics {
                    return Err("--fixture-diagnostics may be specified only once".into());
                }
                fixture_diagnostics = true;
            } else if arg == "--threads" {
                if threads.is_some() {
                    return Err("--threads may be specified only once".into());
                }
                threads = Some(
                    args.next()
                        .ok_or("--threads requires a positive count")?
                        .parse()?,
                );
            } else if arg.starts_with("--") {
                return Err(
                    "usage: --ethblock-census [--threads N] [--trusted-advice [--fixture-diagnostics]] ELF INPUT EXPECTED_OUTPUT".into(),
                );
            } else {
                paths.push(arg);
            }
        }
        let [elf_path, input_path, output_path]: [String; 3] = paths
            .try_into()
            .map_err(|_| "usage: --ethblock-census [--threads N] [--trusted-advice [--fixture-diagnostics]] ELF INPUT EXPECTED_OUTPUT")?;
        if fixture_diagnostics && !trusted_advice {
            return Err("--fixture-diagnostics requires --trusted-advice".into());
        }
        Ok(Self {
            elf_path,
            input_path,
            output_path,
            threads,
            trusted_advice,
            fixture_diagnostics,
        })
    }
}

pub(super) fn census() -> Result<(), BenchError> {
    let options = CensusOptions::parse(std::env::args().skip(2))?;
    if options.fixture_diagnostics {
        run_census::<true>(options)
    } else {
        run_census::<false>(options)
    }
}

#[expect(clippy::print_stdout, reason = "the census emits one JSON result")]
fn run_census<const DIAGNOSTICS: bool>(options: CensusOptions) -> Result<(), BenchError> {
    let start = Instant::now();
    let CensusOptions {
        elf_path,
        input_path,
        output_path,
        threads,
        trusted_advice,
        fixture_diagnostics: _,
    } = options;
    let elf = std::fs::read(&elf_path)?;
    let input = postcard::to_stdvec(&std::fs::read(&input_path)?)?;
    let mut expected = std::fs::read(&output_path)?;
    if expected.len() != 72 {
        return Err("expected root/hash/gas must be exactly 72 bytes".into());
    }
    let (mut config, _) = block_memory(&elf)?;
    let advised = config.max_untrusted_advice_size != 0;
    expected.resize(usize::try_from(config.max_output_size)?, 0);
    let mut configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    if advised {
        configuration = configuration.with(Addon::Xbigint);
    }
    if trusted_advice {
        if advised {
            return Err("trusted advice census requires the archived guest layout".into());
        }
        config.max_trusted_advice_size = config.max_input_size;
        config.max_input_size = 0;
    }
    let program =
        preprocess_with_configuration(&elf, config, DecodeMode::DataHoles, configuration)?;
    let decoded =
        decode_elf_with_mode(&elf, &configuration.source_profile(), DecodeMode::DataHoles)?;
    let instructions = decoded
        .instructions
        .iter()
        .map(|instruction| Instruction::new(instruction, &program.bytecode))
        .collect::<Result<_, _>>()?;
    let inventory = DIAGNOSTICS.then(|| SourceInventory::new(&decoded.instructions));
    drop(decoded);
    let available_threads = std::thread::available_parallelism()?.get();
    let threads = threads.map_or(available_threads, NonZeroUsize::get);
    let thread_policy = if threads == available_threads {
        "all cores"
    } else {
        "fixed threads"
    };
    let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;
    let memory = MemoryLayout::try_new(&program.memory_config)?;
    if DIAGNOSTICS {
        fixture::check_setup(&elf, &input, &expected, program.entry_pc, &memory)?;
    }
    let mut cuts = DIAGNOSTICS.then(|| CutPlanner::new(&program.bytecode));
    let setup_s = start.elapsed().as_secs_f64();
    let trace_start = Instant::now();
    let mut adapted_rows = 0usize;
    let mut records = 0usize;
    let mut gaps = KeccakGaps::default();
    let markers = Mutex::new(CallMarkers::default());
    let adapter = IncrementalMemoryCallAdapter::new(
        &program.bytecode,
        &program.image,
        memory,
        program.entry_pc,
        |batch: MemoryCallBatch<'_>| -> Result<(), FactEmissionError<IoError>> {
            adapted_rows += batch.facts.len();
            if let Some(cuts) = &mut cuts {
                cuts.observe(batch.facts)
                    .map_err(FactEmissionError::Destination)?;
            }
            if batch.ports.is_empty() {
                return Ok(());
            }
            let mut markers = markers.lock().map_err(|_| {
                FactEmissionError::Destination(IoError::other("call marker lock poisoned"))
            })?;
            for port in batch.ports {
                if let PortCall::Keccak(flavour) = port.call {
                    let marker = markers
                        .take(flavour)
                        .map_err(FactEmissionError::Destination)?;
                    gaps.observe(port.cycle, marker)
                        .map_err(FactEmissionError::Destination)?;
                    records += 1;
                }
            }
            Ok(())
        },
    )?;
    let (public_input, untrusted_input, trusted_input) = if trusted_advice {
        (Vec::new(), Vec::new(), input)
    } else if advised {
        (Vec::new(), input, Vec::new())
    } else {
        (input, Vec::new(), Vec::new())
    };
    let TraceOutput {
        trace,
        device,
        advice_tape,
        ..
    } = pool.install(|| {
        trace_source_into(
            elf,
            TraceInputs::new(
                public_input,
                untrusted_input,
                trusted_input,
                program.memory_config,
            ),
            DecodeMode::DataHoles,
            &program.bytecode,
            NonZeroUsize::new(SOURCE_BATCH).ok_or("zero source batch")?,
            Census::<_, DIAGNOSTICS> {
                adapter,
                markers: &markers,
                instructions,
                inventory,
                m: MCounts::default(),
                source_rows: 0,
                unaligned: 0,
                straddles: 0,
                calls: [0; 4],
                started: trace_start,
                next_progress: 1 << 24,
            },
        )
        .map_err(BenchError::from)
    })?;
    let Census {
        adapter,
        inventory,
        m,
        source_rows,
        unaligned,
        straddles,
        calls,
        ..
    } = trace;
    let (adapted, _) = adapter.finish()?;
    let trace_s = trace_start.elapsed().as_secs_f64();
    let terminal = CycleFacts::stall(&program.bytecode, adapted.final_pc).is_some();
    if !terminal || device.panic {
        return Err("block trace did not reach the success halt".into());
    }
    if device.outputs != expected {
        return Err("block output differs from expected result".into());
    }
    if adapted.source_rows != adapted_rows
        || m.live.iter().sum::<u64>() != m.live_records()
        || calls.iter().sum::<u64>() != records as u64
    {
        return Err("block census counters disagree with adapter".into());
    }
    let marker_counts = markers
        .lock()
        .map_err(|_| IoError::other("call marker lock poisoned"))?;
    marker_counts.check_empty()?;
    if marker_counts.produced != records || marker_counts.consumed != records {
        return Err("source and adapted call-marker counts differ".into());
    }
    gaps.finish(adapted.source_rows, m.live_records())?;
    let source_cycles = source_rows as u64;
    let source_m_instructions = m.source.iter().sum::<u64>();
    let discarded_m_instructions = source_m_instructions
        .checked_sub(m.live_records())
        .ok_or("live M records exceed source M instructions")?;
    let mut usage = MaybeUninit::<rusage>::uninit();
    // SAFETY: getrusage initializes this correctly sized output on success.
    if unsafe { libc::getrusage(RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return Err(IoError::last_os_error().into());
    }
    // SAFETY: the successful call initialized usage.
    let peak = unsafe { usage.assume_init() }.ru_maxrss as u64;
    let peak_rss_bytes = if cfg!(target_os = "macos") {
        peak
    } else {
        peak * 1024
    };
    let mut result = json!({
        "kind": "ethblock_census", "elf": elf_path, "input": input_path,
        "configuration": configuration.to_string(), "thread_policy": thread_policy,
        "threads": threads, "available_threads":available_threads, "source_cycles": source_cycles,
        "source_expanded_cycles": source_rows, "adapted_cycles": adapted.source_rows,
        "log_T": adapted.padded_rows.ilog2(), "log_K_ram": adapted.log_K_ram,
        "sampler_log_K_ram": adapted.log_K_ram,
        "m_counts": MCounts::inventory(&m.live),
        "m_count_scope":"lowered row modes; discarded destinations have no live record",
        "source_m_counts":MCounts::inventory(&m.source),
        "source_m_instructions":source_m_instructions,
        "discarded_m_instructions":discarded_m_instructions,
        "direct_live_records": m.direct, "general_live_records": m.general,
        "keccak_permutations": records, "keccak_calls_by_flavour": calls,
        "unaligned_accesses": unaligned, "straddling_accesses": straddles,
        "setup_s": setup_s, "trace_s": trace_s, "peak_rss_bytes": peak_rss_bytes,
        "output_checked": true,
        "keccak_free_candidates":gaps.summary(),
        "call_marker_counts":{"source":marker_counts.produced,"adapted":marker_counts.consumed,
            "peak_pending":marker_counts.peak_pending,"final_pending":marker_counts.pending.len()},
    });
    if trusted_advice {
        result["input_route"] = json!("trusted_advice");
        result["public_input_bytes"] = json!(device.inputs.len());
        result["trusted_advice_bytes"] = json!(device.trusted_advice.len());
        result["untrusted_advice_bytes"] = json!(device.untrusted_advice.len());
        result["runtime_advice_tape_bytes"] = json!(advice_tape.as_ref().map_or(0, Vec::len));
        result["output_bytes"] = json!(device.outputs);
        result["terminal"] = json!(terminal);
        result["panic"] = json!(device.panic);
    }
    if DIAGNOSTICS {
        result["fixture_diagnostics"] = json!({
            "dynamic_source_instruction_counts":inventory
                .ok_or("missing source inventory")?
                .finish(source_cycles)?,
            "cut_plan":cuts
                .ok_or("missing cut inventory")?
                .finish(adapted.source_rows, m.live_records(), records)?,
        });
        fixture::check_trace(&result)?;
    }
    println!("{result}");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    #[expect(clippy::unwrap_used, reason = "literal census CLI fixtures")]
    fn census_accepts_explicit_threads_and_defaults_to_all_cores() {
        use super::CensusOptions;

        let default =
            CensusOptions::parse(["guest", "input", "expected"].map(String::from).into_iter())
                .unwrap();
        assert!(default.threads.is_none());
        assert!(!default.trusted_advice);
        assert!(!default.fixture_diagnostics);
        for args in [
            ["--threads", "4", "guest", "input", "expected"],
            ["guest", "input", "expected", "--threads", "4"],
        ] {
            let options = CensusOptions::parse(args.map(String::from).into_iter()).unwrap();
            assert_eq!(options.threads.map(|count| count.get()), Some(4));
            assert_eq!(options.elf_path, "guest");
        }
        assert!(CensusOptions::parse(
            ["guest", "input", "expected", "--threads", "0"]
                .map(String::from)
                .into_iter()
        )
        .is_err());
        let advice = CensusOptions::parse(
            [
                "--trusted-advice",
                "guest",
                "input",
                "expected",
                "--fixture-diagnostics",
            ]
            .map(String::from)
            .into_iter(),
        )
        .unwrap();
        assert!(advice.trusted_advice);
        assert!(advice.fixture_diagnostics);
        for flags in [
            vec!["--fixture-diagnostics"],
            vec!["--trusted-advice", "--trusted-advice"],
            vec![
                "--trusted-advice",
                "--fixture-diagnostics",
                "--fixture-diagnostics",
            ],
        ] {
            assert!(CensusOptions::parse(
                ["guest", "input", "expected"]
                    .into_iter()
                    .chain(flags)
                    .map(String::from)
            )
            .is_err());
        }
        assert!(CensusOptions::parse(
            [
                "guest",
                "input",
                "expected",
                "--threads",
                "4",
                "--threads",
                "8"
            ]
            .map(String::from)
            .into_iter()
        )
        .is_err());
    }

    #[test]
    #[expect(clippy::unwrap_used, reason = "literal lowering regression")]
    fn discarded_mul_has_no_live_census_record_or_gap_prefix() {
        use super::*;
        use binary_jolt_arith::Layout;
        use binary_jolt_isa::decode_instruction;

        let pc = 0x8000_0000;
        let profile = Configuration::RV64I.with(Addon::M).source_profile();
        let instructions = [
            decode_instruction(0x0262_8033, pc, false, &profile).unwrap(), // MUL x0,x5,x6
            decode_instruction(0x0262_83b3, pc + 4, false, &profile).unwrap(), // MUL x7,x5,x6
        ];
        let layout =
            Layout::new_with_configuration(4, 6, pc, Configuration::RV64I.with(Addon::M)).unwrap();
        let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
        let mut counts = MCounts::default();
        counts.observe(&Instruction::new(&instructions[0], &bytecode).unwrap());
        assert_eq!(counts.source[MOpcode::MUL as usize], 1);
        assert_eq!(counts.live_records(), 0);
        assert_eq!(counts.live[MOpcode::MUL as usize], 0);
        let mut gaps = KeccakGaps::default();
        gaps.finish(2 << 20, counts.live_records()).unwrap();
        assert_eq!(gaps.zero_m[0].len(), 1);
        assert_eq!(gaps.zero_m[0][0].m_upper, 0);
        counts.observe(&Instruction::new(&instructions[1], &bytecode).unwrap());
        assert_eq!(counts.source[MOpcode::MUL as usize], 2);
        assert_eq!(counts.live[MOpcode::MUL as usize], 1);
        assert_eq!(counts.direct, 1);
        assert_eq!(counts.general, 0);
        assert_eq!(counts.live_records(), 1);
    }
}
