use ::keccak::Keccak;
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_isa::{
    BigintFlavour, BinaryJoltExtension as Extension, GfPairWords, KeccakCall, PortCall, PortCounts,
    PortCycle, PortWords,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_riscv::{RamAccess, JOLT_SUCCESS_WORD};
use num_bigint::BigUint;
use rayon::ThreadPoolBuilder;
use std::convert::Infallible;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::*;

mod bigint_vectors;
mod binary_products;
pub(super) mod keccak_vectors;

const ENTRY: u64 = RAM_START_ADDRESS;

fn setup(backend: &SourceTracerBackend, words: &[u32]) -> SourceExecution {
    let profile = Profile::RV64I
        .with(Extension::Xkeccak)
        .with(Extension::Xbigint);
    let (program, inputs) = setup_program(words);
    backend
        .start_execution_mode(&program, inputs, Some(profile), None)
        .unwrap()
}

fn setup_program(words: &[u32]) -> (JoltProgram, TraceInputs) {
    let program = JoltProgram::from_elf_bytes(build_elf64(words, &[], StrtabOrder::GnuLd));
    let config = MemoryConfig {
        program_size: Some(0x1000),
        stack_size: 0x1000,
        heap_size: 0x1018,
        ..MemoryConfig::default()
    };
    (program, TraceInputs::new(vec![], vec![], vec![], config))
}

fn integer(limbs: &[u64]) -> BigUint {
    let bytes: Vec<_> = limbs.iter().flat_map(|word| word.to_le_bytes()).collect();
    BigUint::from_bytes_le(&bytes)
}

fn scalar_call(memory: &mut [u64], bases: [usize; 3], call: PortCall) -> Vec<PortWords> {
    let (lengths, writer) = match call {
        PortCall::Keccak(KeccakCall::KeccakF) => (&[25][..], 0),
        PortCall::Keccak(KeccakCall::KeccakFXor) => (&[25, 17][..], 0),
        PortCall::Bigint(flavour) if flavour.is_inverse() => (&[4, 4][..], 1),
        _ => (&[4, 4, 4][..], 2),
    };
    let mut ports: Vec<_> = bases
        .into_iter()
        .zip(lengths)
        .map(|(base, &len)| PortWords {
            first_address: ENTRY + 8 * base as u64,
            pre_words: memory[base..base + len].to_vec(),
            xor_deltas: None,
        })
        .collect();
    let a = &ports[0].pre_words;
    let output = match call {
        PortCall::Bigint(flavour) => {
            let modulus = integer(&flavour.modulus());
            let a = integer(a);
            let result = if flavour.is_inverse() {
                a.modpow(&(&modulus - 2u32), &modulus)
            } else {
                (a * integer(&ports[1].pre_words)) % modulus
            };
            let mut limbs = result.to_u64_digits();
            limbs.resize(4, 0);
            limbs
        }
        PortCall::Keccak(flavour) => {
            let mut state = [0; 25];
            state[..a.len()].copy_from_slice(a);
            if a.len() == 4 {
                state[4..8].copy_from_slice(&ports[1].pre_words);
                let sha3 = flavour == KeccakCall::Sha3_256_64;
                state[8] = if sha3 { 6 } else { 1 };
                state[16] = 1 << 63;
            } else if flavour == KeccakCall::KeccakFXor {
                for (lane, word) in state.iter_mut().zip(&ports[1].pre_words) {
                    *lane ^= word;
                }
            }
            Keccak::new().with_f1600(|permute| permute(&mut state));
            state[..lengths[writer]].to_vec()
        }
    };
    let old = &ports[writer].pre_words;
    ports[writer].xor_deltas = Some(
        old.iter()
            .zip(&output)
            .map(|(old, new)| old ^ new)
            .collect(),
    );
    memory[bases[writer]..bases[writer] + output.len()].copy_from_slice(&output);
    ports
}

#[derive(Default, Debug)]
struct Collected {
    gf_pairs: Vec<GfPairWords>,
    rows: Vec<SourceTraceRow>,
    ports: Vec<PortCycle>,
    counts: PortCounts,
    records: ExecutionRecords,
}

impl SourceChunkSink for Collected {
    type Output = Self;
    type Error = Infallible;
    const RECORD_PRECOMPILES: bool = true;

    fn push(&mut self, _: SourceChunk) -> Result<(), Self::Error> {
        panic!("port execution must deliver facts with the scalar chunk");
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        counts: PortCounts,
    ) -> Result<(), Self::Error> {
        assert_eq!(chunk.first_cycle, self.rows.len());
        self.rows.extend(chunk.rows);
        self.gf_pairs.extend(chunk.gf_pairs);
        self.ports.extend(ports);
        assert_eq!(counts.rows, self.rows.len());
        self.counts = counts;
        Ok(())
    }

    fn push_with_records(
        &mut self,
        chunk: SourceChunk,
        ports: Option<(Vec<PortCycle>, PortCounts)>,
        records: ExecutionRecords,
    ) -> Result<(), Self::Error> {
        self.records.append(records);
        if let Some((ports, counts)) = ports {
            self.push_with_ports(chunk, ports, counts)
        } else {
            assert_eq!(chunk.first_cycle, self.rows.len());
            self.rows.extend(chunk.rows);
            self.gf_pairs.extend(chunk.gf_pairs);
            Ok(())
        }
    }

    fn finish(self, _: ExecutionDimensions) -> Result<Self, Self::Error> {
        Ok(self)
    }
}

fn compare_call(backend: &SourceTracerBackend, call: PortCall, offsets: [u64; 3]) {
    let opcode = match call {
        PortCall::Keccak(flavour) => flavour.word(),
        PortCall::Bigint(flavour) => flavour.word(),
    };
    let mut execution = setup(backend, &[opcode, opcode, 0x0012_8293, JOLT_SUCCESS_WORD]);
    let cpu = &mut execution.cpu;
    let data = cpu.ram.jolt_device.memory_layout.heap_end - 0x200;
    let addresses = offsets.map(|offset| data + 8 * offset);
    cpu.x[10..13].copy_from_slice(&addresses.map(|address| address as i64));
    for word in 0..25u64 {
        cpu.ram
            .store_doubleword_raw(data + 8 * word, (101 + word).rotate_left(word as u32));
    }
    let mut memory = cpu.ram.data.flat_parts().0.to_vec();
    let bases = addresses.map(|address| ((address - ENTRY) / 8) as usize);
    let expected = [(); 2].map(|()| scalar_call(&mut memory, bases, call));
    let output = backend
        .stream(execution, Collected::default(), true)
        .unwrap();
    assert_eq!(output.dimensions.trace_length, 3);
    assert_eq!(output.trace.ports.len(), 2);
    match call {
        PortCall::Keccak(_) => {
            let cycles: Vec<_> = output
                .trace
                .records
                .keccak
                .iter()
                .map(|record| record.cycle)
                .collect();
            assert_eq!(cycles, [0, 1]);
        }
        PortCall::Bigint(_) => {
            let cycles: Vec<_> = output
                .trace
                .records
                .bigint
                .iter()
                .map(|record| record.cycle)
                .collect();
            assert_eq!(cycles, [0, 1]);
        }
    }
    for (cycle, (fact, ports)) in output.trace.ports.iter().zip(&expected).enumerate() {
        assert_eq!((fact.cycle, fact.call, &fact.ports), (cycle, call, ports));
    }
    let mut counts = PortCounts {
        rows: 3,
        words: 0,
        writes: 0,
    };
    for port in expected.iter().flatten() {
        counts.words += port.pre_words.len();
        counts.writes += port.xor_deltas.as_ref().map_or(0, Vec::len);
    }
    assert_eq!(output.trace.counts, counts);
    for (cycle, row) in output.trace.rows[..2].iter().enumerate() {
        let pc = ENTRY + 4 * cycle as u64;
        assert_eq!(row.instruction_index(), cycle as u32);
        assert_eq!((row.pc(), row.next_pc()), (pc, pc + 4));
        let operands = [row.rs1_value(), row.rs2_value(), row.rd_pre_value()];
        assert_eq!(operands, addresses);
        assert_eq!(row.rd_post_value(), addresses[2]);
        assert_eq!(row.ram_access(), RamAccess::NoOp);
    }
    let expected_bytes: Vec<_> = memory
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .enumerate()
        .filter(|&(_, byte)| byte != 0)
        .map(|(offset, byte)| (ENTRY + offset as u64, byte))
        .collect();
    assert_eq!(output.final_memory.unwrap().bytes, expected_bytes);
}

// keep: (c) independent scalar execution agrees across aliases, adjacent calls and chunk routes.
#[test]
fn port_call_atomic_semantics() {
    let calls: Vec<_> = (0..4)
        .map(|index| PortCall::Keccak(KeccakCall::from_index(index).unwrap()))
        .chain(BigintFlavour::all().map(PortCall::Bigint))
        .collect();
    for (threads, incremental) in [(1, false), (3, false), (3, true)] {
        let pool = ThreadPoolBuilder::new().num_threads(threads);
        let mut backend = SourceTracerBackend::with_chunk_size(0, 1);
        if incremental {
            backend = backend.with_streaming_rows(NonZeroUsize::MIN);
        }
        pool.build().unwrap().install(|| {
            for &call in &calls {
                compare_call(&backend, call, [0, 0, 0]);
                compare_call(&backend, call, [0, 1, 2]);
            }
        });
    }
}

// keep: (a) rejection leaves RAM, registers, and every fact collector at the pre-call state.
#[test]
fn port_call_rejections_are_atomic() {
    for case in 0..6 {
        let inverse = case == 3;
        let flavour = BigintFlavour::from_slot(0, inverse).unwrap();
        let mut execution = setup(
            &SourceTracerBackend::default(),
            &[flavour.word(), JOLT_SUCCESS_WORD],
        );
        let cpu = &mut execution.cpu;
        let layout = &mut cpu.ram.jolt_device.memory_layout;
        let input = layout.heap_end - 0x200;
        let mut output = layout.heap_end - 32;
        let bounds = |address| Err(SourceTraceError::OutOfBounds { pc: ENTRY, address });
        let expected = match case {
            0 => Ok(false),
            1 => {
                output += 1;
                Err(SourceTraceError::MisalignedAccess {
                    pc: ENTRY,
                    address: output,
                    width: 8,
                })
            }
            2 => {
                // The last word remains mapped while its last byte falls outside the heap.
                layout.heap_end -= 1;
                bounds(output + 24)
            }
            3 => Err(SourceTraceError::NonInvertibleBigint { pc: ENTRY }),
            _ => {
                output = layout.stack_end - 24;
                let domain = layout.max_ram_k().unwrap() as u64;
                cpu.ram.source_protected_words =
                    Some(ProtectedWords::new(layout, ENTRY, 2, domain).unwrap());
                cpu.ram
                    .store_doubleword_raw(output + 24, u64::from(case == 4));
                match case {
                    4 => bounds(output + 24),
                    _ => Ok(false),
                }
            }
        };
        let second = if inverse { output } else { input };
        cpu.x[10..13].copy_from_slice(&[input as i64, second as i64, output as i64]);
        if !inverse {
            cpu.ram.store_doubleword_raw(input, 3);
            cpu.ram.store_doubleword_raw(output & !7, 7);
        }
        let (memory, touched) = cpu.ram.data.flat_parts();
        let memory = memory.to_vec();
        let registers = cpu.x;
        let (mut rows, mut seconds, mut calls) = (Vec::new(), Vec::new(), CallRecords::default());
        let result = execution.program.run_steps(
            &mut execution.cpu,
            &mut execution.dimensions,
            RowSink::WithSecondWords {
                rows: &mut rows,
                second_words: &mut seconds,
                calls: &mut calls,
            },
            Some(1),
        );
        assert_eq!(result, expected);
        let cpu = &execution.cpu;
        assert_eq!(cpu.x, registers);
        let count = usize::from(result.is_ok());
        assert_eq!((rows.len(), calls.ports.len()), (count, count));
        assert_eq!(seconds, [] as [SecondWord; 0]);
        assert_eq!(
            (execution.dimensions.trace_length, cpu.trace_len),
            (count, count)
        );
        assert_eq!(cpu.read_pc(), ENTRY + 4 * count as u64);
        if result.is_err() {
            assert_eq!(cpu.ram.data.flat_parts(), (memory.as_slice(), touched));
            assert_eq!(execution.dimensions, ExecutionDimensions::default());
        }
    }
}
