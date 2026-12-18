//! Stream a pinned verifier execution into disjoint row and instruction counts.

#[path = "ledger/nodes.rs"]
mod ledger_nodes;
#[path = "ledger/opcodes.rs"]
mod ledger_opcodes;
#[path = "ledger/runtime.rs"]
mod ledger_runtime;
#[path = "ledger/stages.rs"]
mod ledger_stages;

pub(super) use ledger_nodes::NodeProfile;

use crate::{
    corpus::{Guest, PROFILE},
    envelope::PHASE_WORD,
    outer::{verify_pinned, Input, OUTER_SUCCESS},
    provenance::sha256,
};
use binary_jolt_arith::KeccakCall;
use binary_jolt_isa::{BinaryJoltExtension, BinaryMultiply};
use common::constants::RAM_START_ADDRESS;
use jolt_program::execution::{JoltProgram, TraceInputs};
use jolt_riscv::{RamAccess, SourceInlineKey, SourceInstructionKind as Kind};
use ledger_opcodes::{Histogram, Opcode, Opcodes};
use ledger_runtime::{Routine, RuntimeRoutines, MEMORY};
use ledger_stages::{Site, Stages};
use object::{File as ObjectFile, Object, ObjectSymbol};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::ops::Range;
use std::{error::Error, fs, fs::File, io::BufWriter, io::Write, path::Path, time::Instant};

const PHASES: [&str; 4] = ["preparation", "decode", "verify", "export"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Count {
    instructions: u64,
    rows: u64,
}

impl Count {
    fn observe(&mut self, origin: bool) {
        self.instructions += u64::from(origin);
        self.rows += 1;
    }

    fn add(&mut self, other: Self) {
        self.instructions += other.instructions;
        self.rows += other.rows;
    }

    fn json(self) -> Value {
        json!({"instructions": self.instructions, "rows": self.rows})
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Keccak(KeccakCall),
    Pair(BinaryMultiply),
    Carryless(BinaryMultiply),
    WordMultiply,
    Other,
}

impl Operation {
    fn decode(kind: Kind, inline: Option<SourceInlineKey>) -> Self {
        if let Some(keccak) = inline.and_then(KeccakCall::from_key) {
            Self::Keccak(keccak)
        } else if let Some(op) = inline.and_then(BinaryMultiply::from_key) {
            if op.extension() == BinaryJoltExtension::Xgf128 {
                Self::Pair(op)
            } else {
                Self::Carryless(op)
            }
        } else if matches!(
            kind,
            Kind::MUL | Kind::MULW | Kind::MULH | Kind::MULHU | Kind::MULHSU
        ) {
            Self::WordMultiply
        } else {
            Self::Other
        }
    }
}

struct Instruction {
    pc: u64,
    operation: Operation,
    opcode: Opcode,
    routine: Option<Routine>,
    call: bool,
    stage: Option<Site>,
    planning: Option<Site>,
    counts: [Count; 4],
}

#[derive(Default)]
struct MemoryCall {
    calls: u64,
    bytes: u64,
    rows: u64,
    aligned_bytes: u64,
}

struct MemoryLedger {
    functions: [Range<u64>; 3],
    registers: [u64; 3],
    return_address: u64,
    active: Option<(usize, usize, u64)>,
    calls: BTreeMap<(usize, usize, u64), MemoryCall>,
}

impl MemoryLedger {
    fn new(object: &ObjectFile<'_>) -> Self {
        let functions = MEMORY.map(|name| {
            object
                .symbols()
                .find(|symbol| symbol.name() == Ok(name))
                .map_or(0..0, |symbol| {
                    symbol.address()..symbol.address() + symbol.size()
                })
        });
        Self {
            functions,
            registers: [0; 3],
            return_address: 0,
            active: None,
            calls: BTreeMap::new(),
        }
    }

    fn observe(&mut self, pc: u64, phase: usize) {
        if self
            .active
            .is_some_and(|(_, index, _)| !self.functions[index].contains(&pc))
        {
            self.active = None;
        }
        if let Some(index) = self
            .functions
            .iter()
            .position(|f| f.start == pc && !f.is_empty())
        {
            let key = (phase, index, self.return_address);
            let [dest, source_or_value, size] = self.registers;
            let call = self.calls.entry(key).or_default();
            call.calls += 1;
            call.bytes += size;
            if index == 2 || (dest ^ source_or_value).trailing_zeros() >= 3 {
                call.aligned_bytes += size.saturating_sub(dest.wrapping_neg() & 7) & !7;
            }
            self.active = Some(key);
        }
        if let Some(active) = self.active {
            self.calls.entry(active).or_default().rows += 1;
        }
    }

    fn record_row(&mut self, register: u8, value: u64) {
        match register {
            1 => self.return_address = value,
            10..=12 => self.registers[usize::from(register - 10)] = value,
            _ => {}
        }
    }

    fn json(&self, has_phases: bool) -> Vec<Value> {
        self.calls
            .iter()
            .map(|(&(phase, index, ret), count)| {
                json!({
                    "phase": if has_phases { PHASES[phase] } else { "all" },
                    "function": MEMORY[index],
                    "return_pc": format!("{ret:#x}"),
                    "calls": count.calls,
                    "bytes": count.bytes,
                    "rows": count.rows,
                    "word_aligned_bytes": count.aligned_bytes,
                })
            })
            .collect()
    }
}

impl Instruction {
    fn total(&self) -> Count {
        let mut total = Count::default();
        for count in self.counts {
            total.add(count);
        }
        total
    }
}

#[derive(Default)]
struct Totals {
    keccak: [Count; 4],
    gf: [Count; 3],
    word_multiply: Count,
    residual: Count,
}

impl Totals {
    fn record(&mut self, operation: Operation, count: Count) {
        match operation {
            Operation::Keccak(flavour) => self.keccak[flavour.index()].add(count),
            Operation::Pair(op) => self.gf[usize::from(op.flavour())].add(count),
            Operation::WordMultiply => self.word_multiply.add(count),
            Operation::Carryless(_) | Operation::Other => self.residual.add(count),
        }
    }

    fn json(&self, equal_operand_fmul: u64) -> Value {
        let mut total = self.residual;
        for count in self
            .keccak
            .into_iter()
            .chain(self.gf)
            .chain([self.word_multiply])
        {
            total.add(count);
        }
        json!({
            "total": total.json(),
            "keccak": {
                "keccak_f": self.keccak[0].json(),
                "keccak_f_xor": self.keccak[1].json(),
                "sha3_256_64": self.keccak[2].json(),
                "keccak256_64": self.keccak[3].json(),
            },
            "f128": {
                "fmul128": self.gf[0].json(),
                "fmacc128": self.gf[1].json(),
                "fhorner128": self.gf[2].json(),
                "fmul128_equal_operands": equal_operand_fmul,
            },
            "word_multiply": self.word_multiply.json(),
            "residual": self.residual.json(),
        })
    }
}

pub(super) fn run(
    elf: &Path,
    trap_manifest: &Path,
    context: &Path,
    request: &Path,
    pc_counts: Option<&Path>,
    stage_sites: Option<&Path>,
) -> Result<(), Box<dyn Error>> {
    let elf = fs::read(elf)?;
    let context = fs::read(context)?;
    let request = fs::read(request)?;
    let Guest {
        image,
        preprocessed,
        layout,
        backend,
        input_binding,
        ..
    } = Guest::load(&elf, &fs::read_to_string(trap_manifest)?)?;
    let public_input =
        input_binding.encode_checked(&request, preprocessed.memory_config.max_input_size)?;
    let input = Input::parse(&request, Some(&context)).map_err(|code| {
        format!("ledger requires a framed request for the pinned context ({code})")
    })?;
    let proof_bytes = input.proof.len();
    let inner_log_t = input
        .trace_exponent()
        .map_err(|code| format!("invalid ledger trace exponent ({code})"))?
        .get();
    let inner_configuration = input.configuration.to_string();
    let policy = if input.uses_scoped_integer_admission() {
        "benchmark"
    } else {
        "release"
    };
    let expected = verify_pinned(&request, &context);
    let object = ObjectFile::parse(elf.as_slice())?;
    let symbol = |name| {
        object
            .symbols()
            .find(|symbol| symbol.name().is_ok_and(|value| value == name))
            .map(|symbol| symbol.address())
            .ok_or_else(|| format!("ELF has no {name}"))
    };
    let stack_top = symbol("__stack_top")?;
    let stack_bottom = symbol("__program_end")?;
    let heap_start = symbol("__heap_start")?;
    let phase_address = layout.output_start + PHASE_WORD as u64 * 8;
    let mut memory = pc_counts.is_some().then(|| MemoryLedger::new(&object));
    let elf_sha256 = sha256(&elf);
    let mut stages = stage_sites
        .map(|path| Stages::read(path, &elf_sha256))
        .transpose()?;
    let mut planning = stage_sites
        .map(|path| Stages::read_planning(path, &elf_sha256))
        .transpose()?
        .flatten();
    let opcodes = Opcodes::new();
    let routines = stages.as_ref().map(|_| RuntimeRoutines::new(&object));
    let mut instructions = image
        .instructions
        .iter()
        .map(|instruction| {
            let row = instruction.row();
            let operation = Operation::decode(instruction.kind(), row.inline);
            Instruction {
                pc: row.address as u64,
                operation,
                opcode: opcodes.opcode(instruction.kind(), operation),
                routine: routines
                    .as_ref()
                    .and_then(|routines| routines.at(row.address as u64)),
                call: matches!(instruction.kind(), Kind::JAL | Kind::JALR)
                    && row.operands.rd == Some(1),
                stage: stages
                    .as_ref()
                    .and_then(|stages| stages.site(row.address as u64)),
                planning: planning
                    .as_ref()
                    .and_then(|planning| planning.site(row.address as u64)),
                counts: [Count::default(); 4],
            }
        })
        .collect::<Vec<_>>();
    let mut phase = 0;
    let mut invalid = false;
    let mut equal_fmul = [0; 4];
    let mut stack_initialized = false;
    let mut stack_pointer = stack_top;
    let mut min_stack_pointers = [stack_top; PHASES.len()];
    let mut heap_high_water = heap_start;
    let request_bytes = request.len();
    let request_sha256 = sha256(&request);
    let context_sha256 = sha256(&context);
    let program = JoltProgram::from_elf_bytes_with_profile(elf, PROFILE.base_isa());
    let started = Instant::now();
    let output = backend.try_execute_precompiles_observed_with_pairs(
        &program,
        TraceInputs::new(
            public_input,
            Vec::new(),
            Vec::new(),
            preprocessed.memory_config,
        ),
        |_, row, second, pair| {
            let Some(instruction) = instructions.get_mut(row.instruction_index() as usize) else {
                invalid = true;
                return Ok(());
            };
            let origin = row.pc() == instruction.pc;
            instruction.counts[phase].observe(origin);
            if let Some(stages) = &mut stages {
                stages.observe(
                    row.pc(),
                    origin,
                    instruction.call,
                    instruction.stage,
                    phase,
                    instruction.opcode,
                );
                if let Some(routine) = instruction.routine {
                    stages.observe_routine(phase, routine);
                }
            }
            if let Some(planning) = &mut planning {
                planning.observe(
                    row.pc(),
                    origin,
                    instruction.call,
                    instruction.planning,
                    phase,
                    instruction.opcode,
                );
            }
            if let Some(memory) = &mut memory {
                if origin {
                    memory.observe(row.pc(), phase);
                }
                if let Some(write) = row.registers().rd {
                    memory.record_row(write.register, write.post_value);
                }
            }
            invalid |= matches!(instruction.operation, Operation::Pair(_)) != pair.is_some();
            if matches!(
                instruction.operation,
                Operation::Pair(BinaryMultiply::Fmul128)
            ) {
                equal_fmul[phase] += u64::from(
                    row.rs1_value() == row.rs2_value()
                        && pair.is_some_and(|words| words.rs1_hi == words.rs2_hi),
                );
            }
            if let Some(write) = row.registers().rd.filter(|write| write.register == 2) {
                if stack_initialized {
                    stack_pointer = write.post_value;
                    invalid |= !(stack_bottom..=stack_top).contains(&stack_pointer);
                    min_stack_pointers[phase] = min_stack_pointers[phase].min(stack_pointer);
                } else {
                    stack_initialized = write.post_value == stack_top;
                }
            }
            if row.ram_address() >= heap_start {
                let end = row.ram_address() + if second.is_some() { 16 } else { 8 };
                heap_high_water = heap_high_water.max(end);
            }
            if let RamAccess::Write(write) = row.ram_access() {
                if write.address == phase_address {
                    if write.post_value == phase as u64 + 1 && write.post_value < 4 {
                        phase += 1;
                        min_stack_pointers[phase] = stack_pointer;
                    } else {
                        invalid = true;
                    }
                }
            }
            Ok(())
        },
        drop,
        false,
    )?;
    let seconds = started.elapsed().as_secs_f64();
    let outputs = output.device.outputs.as_chunks::<8>().0;
    let receipt = outputs.first().copied().map(u64::from_le_bytes);
    if invalid
        || !stack_initialized
        || output.device.panic
        || receipt != Some(expected.unwrap_or(0))
    {
        return Err(format!(
            "guest disagrees with pinned verifier: invalid={invalid}, stack_initialized={stack_initialized}, panic={}, receipt={receipt:?}, expected={expected:?}, phase={phase}",
            output.device.panic,
        ).into());
    }
    let mut total = Totals::default();
    let mut phases: [Totals; 4] = Default::default();
    let mut phase_totals = [Count::default(); PHASES.len()];
    let mut histogram = Histogram::default();
    let mut phase_histograms: [Histogram; PHASES.len()] = Default::default();
    for instruction in &instructions {
        let count = instruction.total();
        total.record(instruction.operation, count);
        histogram.record(instruction.opcode, count);
        for (((phase, phase_total), phase_histogram), count) in phases
            .iter_mut()
            .zip(&mut phase_totals)
            .zip(&mut phase_histograms)
            .zip(instruction.counts)
        {
            phase.record(instruction.operation, count);
            phase_total.add(count);
            phase_histogram.record(instruction.opcode, count);
        }
    }
    if phase_totals.iter().map(|count| count.rows).sum::<u64>()
        != output.dimensions.trace_length as u64
        || total
            .keccak
            .iter()
            .chain(&total.gf)
            .any(|count| count.rows != count.instructions)
    {
        return Err("row and instruction counts do not reconcile".into());
    }
    if let Some(stages) = &stages {
        if phase != PHASES.len() - 1 || !stages.reconcile(phase_totals) {
            return Err("stage attribution requires all phases and reconciled counts".into());
        }
    }
    if let Some(planning) = &planning {
        if phase != PHASES.len() - 1 || !planning.reconcile(phase_totals) {
            return Err("planning attribution requires all phases and reconciled counts".into());
        }
    }
    if let Some(path) = pc_counts {
        let mut out = BufWriter::new(File::create(path)?);
        writeln!(out, "pc\tphase\tinstructions\trows")?;
        for instruction in &instructions {
            for (name, count) in PHASES.into_iter().zip(instruction.counts) {
                if count.rows > 0 {
                    let name = if phase == 0 { "all" } else { name };
                    writeln!(
                        out,
                        "{:#x}\t{name}\t{}\t{}",
                        instruction.pc, count.instructions, count.rows
                    )?;
                }
            }
        }
        out.flush()?;
    }
    let word = |index| outputs.get(index).copied().map(u64::from_le_bytes);
    let heap = (phase > 0).then(|| {
        json!({
            "allocations": word(2), "reallocations": word(3), "deallocations": word(4),
            "live_requested_bytes_at_export": word(5), "peak_live_requested_bytes": word(6),
            "retained_bump_bytes": word(7), "total_requested_bytes": word(8),
        })
    });
    let mut phase_counts = Map::new();
    if phase > 0 {
        for ((name, counts), equal) in PHASES.into_iter().zip(phases).zip(equal_fmul) {
            let _ = phase_counts.insert(name.into(), counts.json(equal));
        }
    }
    let phase_opcodes: BTreeMap<_, _> = if phase > 0 {
        PHASES
            .into_iter()
            .zip(
                phase_histograms
                    .iter()
                    .map(|histogram| histogram.json(&opcodes)),
            )
            .collect()
    } else {
        BTreeMap::from([("all", histogram.json(&opcodes))])
    };
    let phase_stack_peaks: Option<BTreeMap<_, _>> = (phase > 0).then(|| {
        PHASES
            .into_iter()
            .zip(min_stack_pointers.map(|sp| stack_top - sp))
            .collect()
    });
    let stack_peak = stack_top - min_stack_pointers.into_iter().min().unwrap_or(stack_top);
    let heap_span = heap_high_water - heap_start;
    let io_words = layout.remapped_word_address(RAM_START_ADDRESS)?;
    let image_end_word = preprocessed.image.last().map_or(0, |&(word, _)| word + 1);
    let report = json!({
        "scope": "pinned WhirBits verifier guest",
        "policy": policy,
        "map_sha256": stages.as_ref().map(|stages| &stages.map_sha256),
        "inner_configuration": inner_configuration,
        "inner_log_T": inner_log_t,
        "elf_sha256": elf_sha256, "request_sha256":request_sha256, "context_sha256":context_sha256,
        "request_bytes":request_bytes, "proof_bytes":proof_bytes, "native_result":format!("{expected:?}"),
        "accepts": expected == Ok(OUTER_SUCCESS) && receipt == Some(OUTER_SUCCESS), "seconds":seconds,
        "trace": total.json(equal_fmul.into_iter().sum()), "phases": phase_counts,
        "opcode_histogram": {
            "total": histogram.json(&opcodes),
            "phases": phase_opcodes,
            "verifier_stages": stages.as_ref().map(|stages| stages.opcodes(&opcodes)),
            "planning_stages": planning.as_ref().map(|planning| planning.opcodes(&opcodes)),
        },
        "stack_peak_bytes_from_sp": stack_peak, "phase_stack_peak_bytes_from_sp": phase_stack_peaks,
        "stack_reserved_bytes": stack_top - stack_bottom, "guard_bytes": heap_start - stack_top,
        "heap_touched_span_bytes": heap_span, "guest_allocator": heap,
        "input_region_bytes":preprocessed.memory_config.max_input_size,
        "io_words": io_words, "image_words": (stack_bottom - RAM_START_ADDRESS) / 8,
        "image_end_word": image_end_word,
        "memory_calls": memory.map(|ledger| ledger.json(phase > 0)),
        "runtime_routine_rows": stages.as_ref().map(Stages::runtime_rows),
        "verifier_stages": stages.as_ref().map(Stages::verifier_stages),
        "cost_partition": stages.as_ref().map(Stages::partition),
        "planning_stages": planning.as_ref().map(Stages::verifier_stages),
        "ram_max_address":output.dimensions.ram_bounds.max().map(u64::from),
    });
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::corpus::InputBinding;

    #[test]
    fn framed_request_fills_region_with_its_length_word() {
        let mut request = vec![0; 524_128];
        let binding = InputBinding::SuppliedLength;
        let input = binding.encode_checked(&request, 524_136).unwrap();
        assert_eq!(input.len(), 524_136);
        assert_eq!(input.first_chunk(), Some(&524_128_u64.to_le_bytes()));

        request.push(0);
        let error = binding.encode_checked(&request, 524_136).unwrap_err();
        assert_eq!(
            error.to_string(),
            "request exceeds the ELF's linked public input region"
        );
    }
}
