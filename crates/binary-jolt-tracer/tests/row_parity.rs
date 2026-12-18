#![cfg(all(
    feature = "test-utils",
    feature = "trace-timing",
    feature = "transpile-experimental"
))]
#![expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "test setup and route failures identify a fixture"
)]

use std::{
    collections::BTreeMap,
    env,
    fmt::{Debug, Write as _},
    fs,
    io::Write as _,
    num::NonZeroUsize,
    path::Path,
    process::{Command, Stdio},
};

use binary_jolt_arith::straddle::LEGACY_STRADDLE_ROWS;
use binary_jolt_arith::{Addon, Configuration, MemoryCall, Mode};
use binary_jolt_isa::{
    DecodeMode, PortCall, PortCounts, PortCycle, Profile, SecondWord, SourceTraceRow,
};
use binary_jolt_trace::{preprocess_with_configuration, Program};
use binary_jolt_tracer::{
    decode_with_mode,
    transpile::{
        NativeBaseProgram, StraddleRows, TraceLogConfig, TranspileError, TranspiledProgram,
        MAX_OVERSHOOT,
    },
    BinaryJoltProgram, SourceChunk, SourceChunkSink, SourceSinkError, SourceTracerBackend,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_program::execution::{ExecutionDimensions, TraceError, TraceInputs, TraceOutput};
use jolt_riscv::{
    NormalizedOperands, RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite,
    SourceInstructionKind as Kind,
};
use rayon::ThreadPoolBuilder;
use thiserror::Error;
use tracer::instruction::Instruction;

const STEP_CAP: usize = 1 << 14;
/// The recovery guest's software Keccak-256 of its output alone runs about 16,000 steps.
const ECRECOVER_STEP_CAP: usize = 1 << 15;

#[derive(Debug, Error)]
#[error("source row cap reached")]
struct StepCap;

#[derive(Default)]
struct CollectedRows {
    rows: Vec<SourceTraceRow>,
    seconds: Vec<SecondWord>,
    ports: Vec<PortCycle>,
    cap: usize,
}

impl CollectedRows {
    fn capped(cap: usize) -> Self {
        Self {
            cap,
            ..Self::default()
        }
    }
}

impl SourceChunkSink for CollectedRows {
    type Output = Self;
    type Error = StepCap;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), StepCap> {
        if chunk.first_cycle + chunk.rows.len() >= self.cap {
            return Err(StepCap);
        }
        assert_eq!(chunk.first_cycle, self.rows.len());
        self.rows.extend(chunk.rows);
        self.seconds.extend(chunk.second_words);
        Ok(())
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), StepCap> {
        self.push(chunk)?;
        self.ports.extend(ports);
        Ok(())
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<Self, StepCap> {
        assert_eq!(self.rows.len(), dimensions.trace_length);
        Ok(self)
    }
}

fn fixture_inputs(elf: &str, program_end: u64) -> TraceInputs {
    let mut memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 4096,
        program_size: Some(program_end - RAM_START_ADDRESS),
    };
    let mut input = 7_u64.to_le_bytes().to_vec();
    let name = elf.rsplit('/').next().unwrap();
    if elf.contains("/act4/") {
        memory.max_input_size = 0;
        memory.max_output_size = 16;
        input.clear();
    } else if elf.contains("/benches/guests/") {
        memory.max_input_size = 16;
        memory.max_output_size = 32;
        memory.stack_size = 65_536;
        memory.heap_size = 1 << 20;
        input = [1_u64.to_le_bytes(), 5_u64.to_le_bytes()].concat();
    } else if elf.contains("/fixtures/standard/") {
        memory = MemoryConfig {
            stack_size: 8192,
            heap_size: 32768,
            program_size: memory.program_size,
            ..MemoryConfig::default()
        };
        // Postcard encodes small unsigned integers in one byte.
        input = match name {
            "memory-ops.elf" => Vec::new(),
            "collatz.elf" => vec![1, 1],
            name if name.contains("chain") => [vec![5; 32], vec![1]].concat(),
            _ => vec![1],
        };
        if name == "btreemap.elf" {
            memory.stack_size = 10_000;
            memory.heap_size = 10_000_000;
        } else if name == "memory-ops.elf" {
            memory.heap_size = 65_536;
        }
    } else if elf.contains("binary-jolt-trace/tests/fixtures/") {
        memory.stack_size = 65_536;
        let input_word = match name {
            "keccak.elf" => 7_u64,
            _ => 1_u64,
        };
        input = input_word.to_le_bytes().to_vec();
    } else if name == "ecrecover-xbigint.elf" {
        memory.max_input_size = 65_408;
        memory.max_output_size = 96;
        memory.stack_size = 65_536;
        memory.heap_size = 0;
        // One record whose r = 5 gives a nonsquare on secp256k1. Recovery
        // exercises the bigint exponentiation before it fails, and the guest
        // hashes a zero key.
        input = vec![0; 8 + 104];
        input[0] = 1;
        input[8 + 63] = 5;
        input[8 + 95] = 1;
    } else if name == "recursion.elf" {
        input = 6_u64.to_le_bytes().to_vec();
    } else if name == "byte-checksum.elf" {
        input = 0_u64.to_le_bytes().to_vec();
    }
    TraceInputs::new(input, Vec::new(), Vec::new(), memory)
}

fn decode(elf: &[u8], profile: Profile) -> Result<(DecodeMode, Vec<Instruction>, u64), TraceError> {
    let decode = |mode| {
        decode_with_mode(elf, &profile, mode)
            .map(|(instructions, _, end, _)| (mode, instructions, end))
    };
    Ok(decode(DecodeMode::Strict).or_else(|_| decode(DecodeMode::DataHoles))?)
}

fn record(output: Option<&mut String>, elf: &str, route: &str, value: &impl Debug) {
    let Some(output) = output else { return };
    // The base manifest has no SHA-256 crate. The gate runs on the Mac's shasum.
    let mut sha = Command::new("shasum")
        .args(["-a", "256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    sha.stdin
        .take()
        .unwrap()
        .write_all(format!("{value:?}").as_bytes())
        .unwrap();
    let result = sha.wait_with_output().unwrap();
    assert!(result.status.success(), "shasum failed for {elf} ({route})");
    let stdout = String::from_utf8(result.stdout).unwrap();
    let digest = stdout.split_whitespace().next().unwrap();
    assert_eq!(digest.len(), 64);
    writeln!(output, "{elf} {route} {digest}").unwrap();
}

fn check_rows(expected: &[SourceTraceRow], actual: &[SourceTraceRow], elf: &str, route: &str) {
    assert_eq!(expected.len(), actual.len(), "{elf} {route} row count");
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(expected, actual, "{elf} {route} row {index}");
    }
}

fn memory_words<T>(output: &TraceOutput<T>) -> BTreeMap<u64, u64> {
    let device = &output.device;
    let layout = &device.memory_layout;
    let mut words = BTreeMap::new();
    for address in (layout.get_lowest_address()..layout.io_end).step_by(8) {
        let bytes = std::array::from_fn(|i| device.load(address + i as u64));
        let word = u64::from_le_bytes(bytes);
        if word != 0 {
            let _ = words.insert(address, word);
        }
    }
    for &(address, byte) in &output.final_memory.as_ref().unwrap().bytes {
        *words.entry(address & !7).or_default() |= u64::from(byte) << ((address & 7) * 8);
    }
    words
}

fn check_streaming(
    native: &TranspiledProgram,
    program: &BinaryJoltProgram,
    inputs: TraceInputs,
    reference: &TraceOutput<CollectedRows>,
    step_cap: usize,
) -> Result<(), TranspileError> {
    let layout = &reference.device.memory_layout;
    let lowest = layout.get_lowest_address();
    let ram_words = ((layout.heap_end - lowest) as usize / 8).next_power_of_two();
    let row_cap =
        (step_cap + reference.trace.seconds.len() * MAX_OVERSHOOT as usize).next_power_of_two();
    let config = TraceLogConfig::with_expanded_geometry(row_cap, ram_words, 1024, 2)?;
    let mut first = vec![0; config.slot_bytes()];
    let mut second = vec![0; config.slot_bytes()];
    let mut expected = Vec::new();
    let mut seconds = reference.trace.seconds.iter().peekable();
    for (index, row) in reference.trace.rows.iter().enumerate() {
        if row.ram_access() != RamAccess::NoOp {
            expected.push(row.ram_pre_value());
            if let Some(second) = seconds.next_if(|word| word.row == index as u64) {
                expected.push(second.pre_value);
            }
        }
    }
    let mut old_words = Vec::new();
    let (output, _) = native.timed_trace_log(
        program,
        inputs,
        config,
        [&mut first, &mut second],
        |window| {
            old_words.extend(window.old_words());
            Ok(())
        },
    )?;
    assert_eq!(old_words, expected);
    assert_eq!(output.dimensions.trace_length, reference.trace.rows.len());
    assert_eq!(output.device, reference.device);
    if let Some(last) = reference.trace.rows.last() {
        assert_eq!(output.trace.final_pc, last.next_pc());
    }
    let observed: BTreeMap<_, _> = output
        .trace
        .final_ram
        .into_iter()
        .enumerate()
        .filter(|&(_, word)| word != 0)
        .map(|(i, word)| (lowest + i as u64 * 8, word))
        .collect();
    assert_eq!(observed, memory_words(reference));
    Ok(())
}

struct LoggedRow {
    index: u32,
    pc: u64,
    next_pc: u64,
    registers: RegisterState,
    access: Option<LoggedAccess>,
}

struct LoggedAccess {
    address: u64,
    old: u64,
    store: bool,
    second: Option<u64>,
}

// Each one-row packet includes high-half writes in its GF pair log.
// The boundaries supply the low register writes. Walking the RAM
// log backwards from the native final image recovers the post-store values.
fn native_base_rows(
    program: &BinaryJoltProgram,
    inputs: TraceInputs,
    mode: DecodeMode,
    instructions: &[Instruction],
    prepared: &Program,
    reference: &TraceOutput<CollectedRows>,
    step_cap: usize,
) -> Result<Vec<SourceTraceRow>, TranspileError> {
    let bytecode = &prepared.bytecode;
    let lowest = bytecode.lowest_address();
    let native = NativeBaseProgram::compile(program, mode, bytecode, None)?;
    let mut run = native.start_capture(program, inputs, step_cap)?;
    let mut by_pc = BTreeMap::new();
    for (index, instruction) in instructions.iter().enumerate() {
        let pc = instruction.address();
        let source = instruction.source_instruction();
        let index = index as u32;
        let _ = by_pc.insert(pc, (index, source));
    }
    let mut logged = Vec::new();
    let mut ports = reference.trace.ports.iter();
    loop {
        let packet = match run.next_packet(1) {
            Err(TranspileError::Buffer { required, .. }) => run.next_packet(required)?,
            result => result?,
        };
        let Some(packet) = packet else { break };
        let mut facts = Vec::new();
        native.visit_cut_facts(&packet, |fact, _| {
            facts.push(fact);
            Ok(())
        })?;
        let rows = facts.len();
        let start = packet.start();
        let end = packet.end();
        assert_eq!(start.source_row, logged.len());
        for call in packet.port_calls() {
            assert_eq!(Some(call), ports.next());
        }
        let mut before = start.registers;
        let mut pairs = packet.gf_pairs().iter();
        let mut old_words = packet.old_words().iter().copied();
        let mut second_words = packet.second_words().iter().peekable();
        for fact in facts {
            let row = &bytecode.rows()[fact.bytecode_index as usize];
            let pc = row.pc;
            let (index, source) = &by_pc[&pc];
            let operands = if source.row().inline.and_then(MemoryCall::from_key).is_some() {
                let (rs1, rs2, rd) = PortCall::ROW_OPERANDS;
                NormalizedOperands {
                    rs1: Some(rs1),
                    rs2: Some(rs2),
                    rd: Some(rd),
                    imm: 0,
                }
            } else {
                source.row().operands
            };
            if matches!(row.mode, Some(Mode::Gf(_))) {
                let pair = pairs.next().unwrap();
                assert_eq!(pair.cycle, logged.len() as u64);
                let high = |r: u8| before[usize::from(r ^ 1)];
                assert_eq!(pair.rs1_hi, high(row.rs1));
                assert_eq!(pair.rs2_hi, high(row.rs2));
                assert_eq!(pair.rd_hi_pre, high(row.rd));
                before[usize::from(row.rd ^ 1)] ^= pair.high_increment();
            }
            let read = |register: u8| RegisterRead {
                register,
                value: before[register as usize],
            };
            let registers = RegisterState {
                rs1: operands.rs1.map(read),
                rs2: operands.rs2.map(read),
                rd: operands.rd.map(|register| {
                    let slot = register as usize;
                    let write = RegisterWrite {
                        register,
                        pre_value: before[slot],
                        post_value: end.registers[slot],
                    };
                    before[slot] = write.post_value;
                    write
                }),
            };
            let access = old_words.next().map(|old| {
                assert_eq!(rows, 1);
                let second = second_words
                    .next_if(|word| word.source_row == logged.len())
                    .map(|word| word.old);
                LoggedAccess {
                    address: lowest + fact.ram_word_index * 8,
                    old,
                    store: matches!(source.kind(), Kind::SB | Kind::SH | Kind::SW | Kind::SD),
                    second,
                }
            });
            logged.push(LoggedRow {
                index: *index,
                pc,
                next_pc: fact.next_pc,
                registers,
                access,
            });
        }
        assert_eq!(end.source_row, logged.len());
        assert!(pairs.next().is_none());
        assert_eq!(before, end.registers);
        assert!(old_words.next().is_none() && second_words.next().is_none());
    }
    assert!(ports.next().is_none());
    let output = run.finish()?;
    assert_eq!(output.device, reference.device);
    assert_eq!(output.final_memory, reference.final_memory);
    let mut words = memory_words(&output);
    let mut rows = Vec::with_capacity(logged.len());
    let mut native_seconds = Vec::new();
    let mut ports = reference.trace.ports.iter().rev().peekable();
    for (index, row) in logged.into_iter().enumerate().rev() {
        if let Some(call) = ports.next_if(|call| call.cycle == index) {
            for port in &call.ports {
                let Some(deltas) = &port.xor_deltas else {
                    continue;
                };
                for (offset, (&old, &delta)) in port.pre_words.iter().zip(deltas).enumerate() {
                    let address = port.first_address + 8 * offset as u64;
                    let post = words.insert(address, old).unwrap_or_default();
                    assert_eq!(old ^ delta, post);
                }
            }
        }
        let access = if let Some(access) = row.access {
            let new = words.insert(access.address, access.old).unwrap_or_default();
            if let Some(old) = access.second {
                let new = words.insert(access.address + 8, old).unwrap_or_default();
                if !access.store {
                    assert_eq!(old, new);
                }
                native_seconds.push(SecondWord {
                    row: index as u64,
                    pre_value: old,
                    post_value: new,
                });
            }
            if access.store {
                RamAccess::Write(RamWrite {
                    address: access.address,
                    pre_value: access.old,
                    post_value: new,
                })
            } else {
                assert_eq!(access.old, new);
                RamAccess::Read(RamRead {
                    address: access.address,
                    value: access.old,
                })
            }
        } else {
            RamAccess::NoOp
        };
        rows.push(SourceTraceRow::new(
            row.index,
            row.pc,
            row.next_pc,
            row.registers,
            access,
        ));
    }
    rows.reverse();
    native_seconds.reverse();
    assert_eq!(reference.trace.seconds, native_seconds);
    Ok(rows)
}

// keep: (d) source rows across the public serial, replay, and native trace routes.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "reports why a committed ELF cannot enter a route"
)]
fn committed_elf_row_parity() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let listed = Command::new("git")
        .args(["ls-files", "--", "*.elf"])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(listed.status.success());
    let files = String::from_utf8(listed.stdout).unwrap();
    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let profile = configuration.source_profile();
    let replay = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let serial = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let [load, load_x0, store] = LEGACY_STRADDLE_ROWS;
    let straddles = StraddleRows {
        load,
        load_x0,
        store,
    };
    let output_path = env::var_os("ROWGATE_OUT");
    let mut output = output_path.as_ref().map(|_| String::new());
    let mut cases = 0;
    let mut covered_keccak_permutation = false;
    let mut covered_ecrecover = false;
    for file in files.lines() {
        let elf = fs::read(root.join(file)).unwrap();
        let (mode, instructions, program_end) = match decode(&elf, profile) {
            Ok(decoded) => decoded,
            Err(error) => {
                eprintln!("{file} decode: {error}");
                continue;
            }
        };
        let inputs = fixture_inputs(file, program_end);
        let step_cap = if file.ends_with("/ecrecover-xbigint.elf") {
            ECRECOVER_STEP_CAP
        } else {
            STEP_CAP
        };
        // Base capture compiles bounded C regions at O0 and dispatches vendor
        // operations through their bytecode plan. The direct emitter compiles
        // the entire ELF into one function at O3.
        let base = instructions.len() > 256
            || instructions
                .iter()
                .any(|instruction| instruction.source_instruction().kind() == Kind::Inline);
        let prepared = base.then(|| {
            preprocess_with_configuration(&elf, inputs.memory_config, mode, configuration)
        });
        let has_calls = instructions.iter().any(|instruction| {
            instruction
                .source_instruction()
                .row()
                .inline
                .and_then(MemoryCall::from_key)
                .is_some()
        });
        if let Some(Err(error)) = &prepared {
            assert!(!has_calls, "{file} memory-call plan: {error}");
        }
        let program = BinaryJoltProgram::from_elf_bytes_with_profile(elf, profile);
        let backend = if let Some(Ok(plan)) = &prepared {
            SourceTracerBackend::for_bytecode(&plan.bytecode, mode)
        } else {
            SourceTracerBackend::default()
                .with_profile(profile)
                .with_decode_mode(mode)
                .with_misaligned_accesses(true)
        };
        // Only the streaming sink can stop a source run before it reaches a halt.
        let admitted = serial.install(|| {
            backend
                .clone()
                .with_streaming_rows(NonZeroUsize::new(step_cap).unwrap())
                .trace_into(&program, inputs.clone(), CollectedRows::capped(step_cap))
        });
        let reference = match admitted {
            Ok(reference) if has_calls => reference,
            Ok(_) => {
                let (
                    TraceOutput {
                        dimensions,
                        trace: rows,
                        device,
                        final_memory,
                        advice_tape,
                    },
                    seconds,
                ) = serial
                    .install(|| backend.trace_with_second_words(&program, inputs.clone()))
                    .unwrap_or_else(|error| panic!("{file} serial: {error}"));
                TraceOutput::with_dimensions(
                    dimensions,
                    CollectedRows {
                        rows,
                        seconds,
                        ..Default::default()
                    },
                    device,
                    final_memory,
                    advice_tape,
                )
            }
            Err(SourceSinkError::Trace(error)) if has_calls => {
                panic!("{file} memory-call trace: {error}");
            }
            Err(error) => {
                eprintln!("{file} source: {error}");
                continue;
            }
        };
        if file.ends_with("/keccak-permutations.elf") {
            assert_eq!(reference.trace.ports.len(), 1, "{file} input 1");
            covered_keccak_permutation = true;
        }
        if file.ends_with("/ecrecover-xbigint.elf") {
            assert!(
                reference
                    .trace
                    .ports
                    .iter()
                    .any(|cycle| matches!(cycle.call, PortCall::Bigint(_))),
                "{file} bigint calls"
            );
            // Keccak-256 of the count 1 as a little-endian word and 64 zero bytes.
            assert_eq!(
                reference.device.outputs,
                [
                    0xd5, 0xca, 0x52, 0x94, 0x9c, 0x12, 0xb1, 0x48, 0x31, 0xf0, 0xe0, 0x6d, 0x52,
                    0x2a, 0x92, 0x69, 0x6e, 0xc6, 0xd8, 0x84, 0x7d, 0x9c, 0xe8, 0xe3, 0xb7, 0xab,
                    0xb4, 0xa1, 0xd0, 0xe9, 0xb3, 0x48,
                ],
                "{file} recovery output"
            );
            covered_ecrecover = true;
        }
        record(output.as_mut(), file, "serial", &reference.trace.rows);

        for (size, route) in [(1, "parallel-1"), (257, "parallel-257")] {
            let backend = backend
                .clone()
                .with_replay_chunk_rows(NonZeroUsize::new(size).unwrap());
            let candidate = if has_calls {
                let candidate = replay
                    .install(|| {
                        backend.trace_into(
                            &program,
                            inputs.clone(),
                            CollectedRows::capped(step_cap),
                        )
                    })
                    .unwrap_or_else(|error| panic!("{file} {route}: {error}"));
                assert_eq!(reference.dimensions, candidate.dimensions, "{file} {route}");
                assert_eq!(reference.device, candidate.device, "{file} {route}");
                assert_eq!(
                    reference.final_memory, candidate.final_memory,
                    "{file} {route}"
                );
                assert_eq!(
                    reference.trace.seconds, candidate.trace.seconds,
                    "{file} {route}"
                );
                assert_eq!(
                    reference.trace.ports, candidate.trace.ports,
                    "{file} {route}"
                );
                candidate.trace.rows
            } else {
                replay
                    .install(|| backend.trace_parallel(&program, inputs.clone()))
                    .unwrap_or_else(|error| panic!("{file} {route}: {error}"))
                    .trace
            };
            check_rows(&reference.trace.rows, &candidate, file, route);
            record(output.as_mut(), file, route, &candidate);
        }

        let rows = if let Some(prepared) = &prepared {
            let prepared = prepared
                .as_ref()
                .unwrap_or_else(|error| panic!("{file} native bytecode: {error}"));
            replay
                .install(|| {
                    native_base_rows(
                        &program,
                        inputs,
                        mode,
                        &instructions,
                        prepared,
                        &reference,
                        step_cap,
                    )
                })
                .unwrap_or_else(|error| panic!("{file} native base: {error}"))
        } else {
            let native = TranspiledProgram::compile_with(&program, mode, Some(straddles))
                .unwrap_or_else(|error| panic!("{file} native compilation: {error}"));
            let mut rows = Vec::with_capacity(step_cap);
            let result = native
                .emit_into(&program, inputs.clone(), rows.spare_capacity_mut())
                .unwrap_or_else(|error| panic!("{file} native execution: {error}"));
            assert!(result.trace <= rows.capacity());
            // SAFETY: successful native emission initializes exactly result.trace rows.
            unsafe { rows.set_len(result.trace) };
            if mode == DecodeMode::Strict {
                check_streaming(&native, &program, inputs, &reference, step_cap)
                    .unwrap_or_else(|error| panic!("{file} native trace log: {error}"));
            }
            rows
        };
        check_rows(&reference.trace.rows, &rows, file, "native");
        record(output.as_mut(), file, "native", &rows);
        if !reference.trace.ports.is_empty() {
            record(
                output.as_mut(),
                file,
                "native-call-records",
                &reference.trace.ports,
            );
        }
        cases += 1;
    }

    assert!(cases > 0);
    assert!(
        covered_keccak_permutation,
        "keccak-permutations.elf reached no routes"
    );
    assert!(covered_ecrecover, "ecrecover-xbigint.elf reached no routes");
    eprintln!("{cases} fixtures across four routes");
    if let (Some(path), Some(output)) = (output_path, output) {
        fs::write(path, output).unwrap();
    }
}
