use std::{
    collections::HashMap,
    env,
    mem::ManuallyDrop,
    path::Path,
    sync::{mpsc, Arc, LazyLock, RwLock},
};

use binary_jolt_arith::{
    integer::{bigint::BigintOutputs, MOpcode},
    records::{BigintCallRecord, ExecutionRecords, KeccakRecord},
    Bytecode,
};
use binary_jolt_isa::{
    DecodeMode, GfPairWords, PortCall, PortCycle, SecondWord, SourceExecutionError,
    SourceTraceError, SourceTraceRow, INSTRUCTION_BYTES,
};
use blake3::{Hash, Hasher};
use common::protected_words::ProtectedWords;
use jolt_program::execution::{TraceError, TraceInputs, TraceOutput};
use jolt_riscv::{RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite};
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};
use tracer::emulator::{cpu::Cpu, terminal::DummyTerminal};
use tracing::field::Empty;

use super::super::{
    base_packets::release::{BaseKey, NodeArtifact},
    base_packets::NodeReplay,
    gf128, NativeBasePacket, NativeBaseProgram, TranspileError,
};
use crate::{
    source_trace::{CallRecords, KeccakTrace, MemoryAccess, SourceProgram, CHUNK},
    BinaryJoltProgram,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ShardedKey {
    base: BaseKey,
    protected: Hash,
}

#[expect(
    unused_results,
    reason = "Hasher::update returns the hasher for chaining"
)]
fn protected_digest(protected_words: Option<&ProtectedWords>) -> Hash {
    let mut hasher = Hasher::new();
    hasher.update(&[u8::from(protected_words.is_some())]);
    if let Some(words) = protected_words {
        hasher.update(&words.ranges().len().to_le_bytes());
        for range in words.ranges() {
            hasher.update(&range.start.to_le_bytes());
            hasher.update(&range.end.to_le_bytes());
        }
    }
    hasher.finalize()
}

impl ShardedKey {
    fn new(
        program: &BinaryJoltProgram,
        bytecode: &Bytecode,
        decode: DecodeMode,
        protected_words: Option<&ProtectedWords>,
    ) -> Result<Self, TranspileError> {
        if program.profile() != bytecode.configuration().source_profile() {
            return Err(TranspileError::Identity);
        }
        Ok(Self {
            base: BaseKey::for_binary_program(program, decode, bytecode),
            protected: protected_digest(protected_words),
        })
    }
}

type ShardedSlot = RwLock<Option<Arc<ShardedNodeKernel>>>;

static SHARDED_NODES: LazyLock<RwLock<HashMap<ShardedKey, Arc<ShardedSlot>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

// Compile shards on a private pool so holding SHARDED_NODES or HostNode's
// OnceLock never waits on global Rayon workers that may be waiting on the same key.
static COMPILE_POOL: LazyLock<Result<ThreadPool, String>> = LazyLock::new(|| {
    ThreadPoolBuilder::new()
        .thread_name(|index| format!("jolt-node-cc-{index}"))
        .build()
        .or_else(|_| {
            ThreadPoolBuilder::new()
                .num_threads(1)
                .thread_name(|index| format!("jolt-node-cc-{index}"))
                .build()
        })
        .map_err(|error| error.to_string())
});

struct OwnedBaseProgram {
    // `base` borrows from `bytecode`; `Drop` drops `base` before freeing `bytecode`.
    base: ManuallyDrop<NativeBaseProgram<'static>>,
    bytecode: *mut Bytecode,
}

// SAFETY: `OwnedBaseProgram` uniquely owns the immutable `Bytecode` heap
// allocation and `NativeBaseProgram<'static>` is `Send + Sync`.
unsafe impl Send for OwnedBaseProgram {}
// SAFETY: shared references only read the immutable `Bytecode` and call
// thread-safe methods on `NativeBaseProgram`.
unsafe impl Sync for OwnedBaseProgram {}

impl Drop for OwnedBaseProgram {
    fn drop(&mut self) {
        // SAFETY: `base` is dropped strictly before freeing `self.bytecode`,
        // which was allocated with `Box::into_raw`.
        unsafe {
            ManuallyDrop::drop(&mut self.base);
            drop(Box::from_raw(self.bytecode));
        }
    }
}

impl OwnedBaseProgram {
    fn compile_owned(
        program: &BinaryJoltProgram,
        decode: DecodeMode,
        bytecode: Box<Bytecode>,
        protected_words: Option<ProtectedWords>,
        artifact: Option<&NodeArtifact>,
    ) -> Result<Self, TranspileError> {
        let raw = Box::into_raw(bytecode);
        // SAFETY: `raw` points to a live, immutable heap `Bytecode` that stays
        // allocated until `OwnedBaseProgram::drop` runs after `base` drops.
        let bytecode = unsafe { &*raw };
        let result =
            NativeBaseProgram::compile_node(program, decode, bytecode, protected_words, artifact);
        match result {
            Ok(base) => Ok(Self {
                base: ManuallyDrop::new(base),
                bytecode: raw,
            }),
            Err(error) => {
                // SAFETY: `base` was not constructed; reclaim `raw`.
                unsafe { drop(Box::from_raw(raw)) };
                Err(error)
            }
        }
    }
}

pub(super) struct ShardedNodeKernel {
    key: ShardedKey,
    decode: DecodeMode,
    capture: Capture,
    m_opcodes: Vec<Option<MOpcode>>,
}

enum Capture {
    Native(Box<OwnedBaseProgram>),
    Replay(NodeReplay),
}

impl Capture {
    fn source(&self) -> &SourceProgram {
        match self {
            Self::Native(owned) => owned.base.source(),
            Self::Replay(replay) => &replay.source,
        }
    }
}

struct ExpandedPacket {
    rows: Vec<SourceTraceRow>,
    second_words: Vec<SecondWord>,
    ports: Vec<PortCycle>,
    gf_pairs: Vec<GfPairWords>,
    records: ExecutionRecords,
    m_counts: [u64; MOpcode::ALL.len()],
}

pub(super) fn compile_sharded_cached(
    program: &Arc<BinaryJoltProgram>,
    bytecode: &Bytecode,
    decode: DecodeMode,
    protected_words: Option<ProtectedWords>,
) -> Result<Arc<ShardedNodeKernel>, TranspileError> {
    let key = ShardedKey::new(program, bytecode, decode, protected_words.as_ref())?;
    let slot = {
        let mut cache = SHARDED_NODES
            .write()
            .map_err(|_| TranspileError::Producer)?;
        Arc::clone(cache.entry(key).or_default())
    };
    let mut guard = slot.write().map_err(|_| TranspileError::Producer)?;
    if let Some(kernel) = guard.as_ref() {
        return Ok(Arc::clone(kernel));
    }
    let kernel = Arc::new(build_sharded_kernel(
        key,
        program,
        bytecode,
        decode,
        protected_words,
    )?);
    *guard = Some(Arc::clone(&kernel));
    Ok(kernel)
}

fn build_sharded_kernel(
    key: ShardedKey,
    program: &Arc<BinaryJoltProgram>,
    bytecode: &Bytecode,
    decode: DecodeMode,
    protected_words: Option<ProtectedWords>,
) -> Result<ShardedNodeKernel, TranspileError> {
    let span = tracing::info_span!(
        "tracer.node.build_sharded_kernel",
        disk_cache = Empty,
        compile_ms = Empty,
    )
    .entered();
    let artifact = env::var_os("BINARY_JOLT_NODE_CACHE_DIR")
        .and_then(|root| NodeArtifact::in_dir(Path::new(&root), key.base, key.protected));
    let pool = COMPILE_POOL
        .as_ref()
        .map_err(|error| TranspileError::Compile(error.clone()))?;
    // Spawn and block on an OS channel rather than calling `pool.install`, which
    // yields back to a calling Rayon worker's pool and can re-enter this lock.
    let (tx, rx) = mpsc::sync_channel(1);
    let compile_program = Arc::clone(program);
    let compile_bytecode = Box::new(bytecode.clone());
    pool.spawn(move || {
        let result = match artifact {
            Some(artifact) => OwnedBaseProgram::compile_owned(
                &compile_program,
                decode,
                compile_bytecode,
                protected_words,
                Some(&artifact),
            )
            .map(Box::new)
            .map(Capture::Native),
            None => {
                NodeReplay::prepare(&compile_program, &compile_bytecode, decode, protected_words)
                    .map(Capture::Replay)
            }
        };
        let _ = tx.send(result);
    });
    let capture = rx.recv().map_err(|_| TranspileError::Producer)??;
    let (status, compile_ms) = match &capture {
        Capture::Native(owned) => {
            let compile = owned.base.timings().compile;
            (
                if compile.is_zero() { "hit" } else { "miss" },
                compile.as_secs_f64() * 1_000.0,
            )
        }
        Capture::Replay(_) => ("disabled", 0.0),
    };
    let _ = span.record("disk_cache", status);
    let _ = span.record("compile_ms", compile_ms);
    let m_opcodes = capture
        .source()
        .instructions
        .iter()
        .map(|instruction| {
            bytecode
                .index_of_pc(instruction.instruction.address())
                .and_then(|index| bytecode.rows().get(index))
                .and_then(|row| row.mode)
                .and_then(MOpcode::from_mode)
        })
        .collect();
    Ok(ShardedNodeKernel {
        key,
        decode,
        capture,
        m_opcodes,
    })
}

impl ShardedNodeKernel {
    pub(super) fn execute_keccak_replay(
        &self,
        program: &Arc<BinaryJoltProgram>,
        bytecode: &Bytecode,
        inputs: TraceInputs,
        protected_words: Option<ProtectedWords>,
        max_source_rows: usize,
        capture_witness: bool,
    ) -> Result<(TraceOutput<KeccakTrace>, [u64; MOpcode::ALL.len()], u64), TranspileError> {
        let requested = ShardedKey::new(program, bytecode, self.decode, protected_words.as_ref())?;
        if requested.base != self.key.base {
            return Err(TranspileError::Identity);
        }
        if requested.protected != self.key.protected {
            let kernel = compile_sharded_cached(program, bytecode, self.decode, protected_words)?;
            return kernel.execute_bound(
                program,
                bytecode,
                inputs,
                max_source_rows,
                capture_witness,
            );
        }
        self.execute_bound(program, bytecode, inputs, max_source_rows, capture_witness)
    }

    fn execute_bound(
        &self,
        program: &BinaryJoltProgram,
        bytecode: &Bytecode,
        inputs: TraceInputs,
        max_source_rows: usize,
        capture_witness: bool,
    ) -> Result<(TraceOutput<KeccakTrace>, [u64; MOpcode::ALL.len()], u64), TranspileError> {
        let mut final_pc = bytecode.decoded_rows().first().map_or(0, |row| row.pc);
        let (tx, rx) = mpsc::channel();
        let mut packet_count = 0_usize;
        let output = rayon::scope(|scope| {
            let source = self.capture.source();
            let emit = |packet: NativeBasePacket| {
                let ordinal = packet_count;
                packet_count += 1;
                final_pc = packet.end().pc;
                let tx = tx.clone();
                let m_opcodes = &self.m_opcodes;
                scope.spawn(move |_| {
                    let result = expand_base_packet(source, m_opcodes, packet, capture_witness);
                    let _ = tx.send((ordinal, result));
                });
                Ok(())
            };
            match &self.capture {
                Capture::Native(owned) => {
                    owned
                        .base
                        .capture(program, inputs, CHUNK, max_source_rows, emit)
                }
                Capture::Replay(replay) => {
                    replay.capture(program, bytecode, inputs, max_source_rows, emit)
                }
            }
        })?;
        drop(tx);

        let mut expanded: Vec<Option<ExpandedPacket>> = (0..packet_count).map(|_| None).collect();
        for (ordinal, result) in rx {
            expanded[ordinal] = Some(result?);
        }
        let mut packets = Vec::with_capacity(packet_count);
        for slot in expanded {
            packets.push(slot.ok_or(TranspileError::TraceLog(
                "missing expanded native node packet",
            ))?);
        }

        let mut m_counts = [0_u64; MOpcode::ALL.len()];
        let mut total_rows = 0_usize;
        let mut total_seconds = 0_usize;
        let mut total_ports = 0_usize;
        let mut total_gf_pairs = 0_usize;
        let mut total_keccak = 0_usize;
        let mut total_bigint = 0_usize;
        let mut total_gf = 0_usize;
        let mut total_carryless = 0_usize;
        for packet in &packets {
            for (dst, &src) in m_counts.iter_mut().zip(&packet.m_counts) {
                *dst += src;
            }
            total_rows += packet.rows.len();
            total_seconds += packet.second_words.len();
            total_ports += packet.ports.len();
            total_gf_pairs += packet.gf_pairs.len();
            total_keccak += packet.records.keccak.len();
            total_bigint += packet.records.bigint.len();
            total_gf += packet.records.gf.len();
            total_carryless += packet.records.carryless.len();
        }

        let trace = if capture_witness {
            let mut rows = Vec::with_capacity(total_rows);
            let mut tail = &mut rows.spare_capacity_mut()[..total_rows];
            let mut dst_spans = Vec::with_capacity(packets.len());
            for packet in &packets {
                let (span, rest) = tail.split_at_mut(packet.rows.len());
                dst_spans.push(span);
                tail = rest;
            }
            dst_spans
                .into_par_iter()
                .zip(packets.par_iter())
                .for_each(|(dst, packet)| {
                    for (slot, row) in dst.iter_mut().zip(&packet.rows) {
                        let _ = slot.write(*row);
                    }
                });
            // SAFETY: every disjoint span was initialized from its packet rows.
            unsafe { rows.set_len(total_rows) };

            let mut second_words = Vec::with_capacity(total_seconds);
            let mut ports = Vec::with_capacity(total_ports);
            let mut gf_pairs = Vec::with_capacity(total_gf_pairs);
            let mut records = ExecutionRecords {
                bigint: Vec::with_capacity(total_bigint),
                keccak: Vec::with_capacity(total_keccak),
                gf: Vec::with_capacity(total_gf),
                carryless: Vec::with_capacity(total_carryless),
            };
            for mut packet in packets {
                drop(packet.rows);
                second_words.append(&mut packet.second_words);
                ports.append(&mut packet.ports);
                gf_pairs.append(&mut packet.gf_pairs);
                records.append(packet.records);
            }
            KeccakTrace {
                rows,
                second_words,
                ports,
                gf_pairs,
                records: Some(records),
            }
        } else {
            let mut ports = Vec::with_capacity(total_ports);
            for mut packet in packets {
                ports.append(&mut packet.ports);
            }
            KeccakTrace {
                ports,
                ..KeccakTrace::default()
            }
        };

        let traced = TraceOutput::with_dimensions(
            output.dimensions,
            trace,
            output.device,
            None,
            output.advice_tape,
        );
        Ok((traced, m_counts, final_pc))
    }
}

fn expand_base_packet(
    program: &SourceProgram,
    m_opcodes: &[Option<MOpcode>],
    packet: NativeBasePacket,
    capture_witness: bool,
) -> Result<ExpandedPacket, SourceExecutionError> {
    let start = packet.start();
    let end = packet.end();
    let span_rows = end
        .source_row
        .checked_sub(start.source_row)
        .ok_or(TraceError::Backend(
            "native node packet has inverted source rows",
        ))?;
    let mut rows = Vec::with_capacity(if capture_witness { span_rows } else { 0 });
    let mut second_out = Vec::with_capacity(if capture_witness {
        packet.second_words().len()
    } else {
        0
    });
    let mut words = packet.old_words().iter().copied();
    let mut second_in = packet.second_words().iter().copied();
    let mut calls = CallRecords::new(capture_witness);
    let mut m_counts = [0_u64; MOpcode::ALL.len()];

    let mut cpu = Cpu::new(Box::new(DummyTerminal::default()));
    cpu.update_pc(start.pc);
    for (dst, &src) in cpu.x[..32].iter_mut().zip(&start.registers) {
        *dst = src as i64;
    }

    let mut cycle = start.source_row;
    while cycle < end.source_row {
        let pc = cpu.read_pc();
        let index = program
            .table
            .lookup(pc)
            .ok_or(SourceTraceError::PcOutsideProgram { pc })?;
        if let Some(opcode) = m_opcodes[index as usize] {
            m_counts[opcode as usize] += 1;
        }
        let instruction = &program.instructions[index as usize];
        let operands = instruction.operands;
        let read = |register| RegisterRead {
            register,
            value: cpu.read_register(register) as u64,
        };
        let rs1 = operands.rs1.map(read);
        let rs2 = operands.rs2.map(read);
        let rd_pre = operands.rd.map(|r| cpu.read_register(r) as u64);
        let access = match instruction.access() {
            None if instruction.port_call().is_some() => {
                cpu.update_pc(pc.wrapping_add(INSTRUCTION_BYTES));
                RamAccess::NoOp
            }
            None => {
                program.execute_nonmemory_with_gf(
                    &mut cpu,
                    index,
                    pc,
                    gf128::multiply,
                    capture_witness.then_some((cycle as u64, &mut calls)),
                )?;
                RamAccess::NoOp
            }
            Some(access) => {
                cpu.update_pc(pc.wrapping_add(INSTRUCTION_BYTES));
                let ea = rs1.map_or(0, |r| r.value).wrapping_add(operands.imm as u64);
                let address = ea & !7;
                let old = words
                    .next()
                    .ok_or(TraceError::Backend("native node log ended inside a row"))?;
                let offset = ea & 7;
                match access {
                    MemoryAccess::Load { width, extend } => {
                        let second = if offset + u64::from(width.bytes()) > 8 {
                            let sw = second_in
                                .next()
                                .filter(|word| word.source_row == cycle)
                                .ok_or(TraceError::Backend(
                                    "native node straddle missing second word",
                                ))?;
                            if capture_witness {
                                second_out.push(SecondWord {
                                    row: cycle as u64,
                                    pre_value: sw.old,
                                    post_value: sw.old,
                                });
                            }
                            Some(sw.old)
                        } else {
                            None
                        };
                        if let Some(rd) = operands.rd {
                            let value = extend(width.extract(old, offset, second));
                            cpu.write_register(usize::from(rd), value);
                        }
                        RamAccess::Read(RamRead {
                            address,
                            value: old,
                        })
                    }
                    MemoryAccess::Store { width } => {
                        let value = rs2.map_or(0, |r| r.value) & width.mask();
                        if offset + u64::from(width.bytes()) > 8 {
                            let sw = second_in
                                .next()
                                .filter(|word| word.source_row == cycle)
                                .ok_or(TraceError::Backend(
                                    "native node straddle missing second word",
                                ))?;
                            if capture_witness {
                                let bits = (offset + u64::from(width.bytes()) - 8) * 8;
                                let mask = (1_u64 << bits) - 1;
                                let post_value = (sw.old & !mask) | (value >> ((8 - offset) * 8));
                                second_out.push(SecondWord {
                                    row: cycle as u64,
                                    pre_value: sw.old,
                                    post_value,
                                });
                            }
                        }
                        RamAccess::Write(RamWrite {
                            address,
                            pre_value: old,
                            post_value: width.merge(old, offset, value),
                        })
                    }
                }
            }
        };
        cpu.x[0] = 0;
        if capture_witness {
            let rd = operands
                .rd
                .zip(rd_pre)
                .map(|(register, pre_value)| RegisterWrite {
                    register,
                    pre_value,
                    post_value: cpu.read_register(register) as u64,
                });
            rows.push(SourceTraceRow::new(
                index,
                pc,
                cpu.read_pc(),
                RegisterState { rs1, rs2, rd },
                access,
            ));
        }
        cycle += 1;
    }

    if words.next().is_some()
        || second_in.next().is_some()
        || cycle != end.source_row
        || cpu.read_pc() != end.pc
        || cpu.x[..32]
            .iter()
            .zip(&end.registers)
            .any(|(&actual, &expected)| actual as u64 != expected)
    {
        return Err(TraceError::Backend("native node log differs from its next checkpoint").into());
    }

    let ports = packet.port_calls().to_vec();
    let mut records = calls.execution.unwrap_or_default();
    if capture_witness {
        if calls.gf_pairs != packet.gf_pairs() {
            return Err(
                TraceError::Backend("native node GF pairs disagree with packet capture").into(),
            );
        }
        for call in &ports {
            match call.call {
                PortCall::Keccak(_) => {
                    records
                        .keccak
                        .push(KeccakRecord::from_cycle(call).map_err(|_| {
                            TraceError::Backend("native node Keccak port call failed validation")
                        })?);
                }
                PortCall::Bigint(flavour) => {
                    let input = BigintCallRecord::input(flavour, &call.ports).ok_or(
                        TraceError::Backend("native node bigint port call has invalid operands"),
                    )?;
                    let outputs = BigintOutputs::from_words(flavour, input).map_err(|_| {
                        TraceError::Backend("native node bigint port call failed evaluation")
                    })?;
                    records.bigint.push(BigintCallRecord {
                        flavour,
                        cycle: call.cycle,
                        outputs,
                    });
                }
            }
        }
    }

    Ok(ExpandedPacket {
        rows,
        second_words: second_out,
        ports,
        gf_pairs: calls.gf_pairs,
        records,
        m_counts,
    })
}
