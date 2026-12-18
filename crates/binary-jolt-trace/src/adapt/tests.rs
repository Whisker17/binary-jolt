use binary_jolt_isa::{DecodeMode, SourceTraceRow};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_riscv::{RamAccess, RegisterState, EBREAK_WORD, JOLT_SUCCESS_WORD};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::{adapt, Adapter, TraceSizing};
use crate::{preprocess, AdapterError, Program};

const ENTRY: u64 = RAM_START_ADDRESS;
const NOP: u32 = 0x0000_0013;
const ROWS: usize = 37;
const HALT_PC: u64 = ENTRY + 4 * ROWS as u64;

#[cfg(target_pointer_width = "64")]
// keep: (b) a single trace refuses the first padded exponent above the cap
#[test]
fn trace_sizing_caps_single_proofs_and_allows_continuation_totals() {
    let max_cycles = 1_usize << 31;
    assert_eq!(
        TraceSizing::Single.padded_len(max_cycles).unwrap(),
        max_cycles
    );
    assert!(matches!(
        TraceSizing::Single.padded_len(max_cycles + 1),
        Err(AdapterError::TraceExponentTooLarge { log_t: 32 })
    ));
    assert_eq!(
        TraceSizing::Streaming.padded_len(max_cycles + 1).unwrap(),
        1_usize << 32
    );
}

fn fixture() -> (Program, MemoryLayout, Vec<SourceTraceRow>) {
    fixture_with_halt(JOLT_SUCCESS_WORD)
}

fn fixture_with_halt(halt: u32) -> (Program, MemoryLayout, Vec<SourceTraceRow>) {
    let mut words = vec![NOP; ROWS];
    words.push(halt);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let config = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x2000,
        program_size: None,
    };
    let program = preprocess(&elf, config, DecodeMode::Strict).unwrap();
    let layout = MemoryLayout::try_new(&program.memory_config).unwrap();
    let rows = (0..ROWS)
        .map(|cycle| {
            let index = cycle as u32;
            let pc = ENTRY + 4 * u64::from(index);
            SourceTraceRow::new(index, pc, pc + 4, RegisterState::default(), RamAccess::NoOp)
        })
        .collect();
    (program, layout, rows)
}

fn adapter<'a>(program: &'a Program, layout: &MemoryLayout) -> Adapter<'a> {
    Adapter::new(
        &program.bytecode,
        &program.image,
        layout.clone(),
        program.entry_pc,
    )
    .unwrap()
}

// keep: (a) the port read extent includes the last active word
#[cfg(feature = "emulator")]
#[test]
fn port_only_high_read_sets_the_access_extent() {
    use super::ports::port_last_address;
    use binary_jolt_isa::PortWords;

    let mut read = PortWords {
        first_address: 0x1000,
        pre_words: vec![7; 4],
        xor_deltas: None,
    };
    assert_eq!(port_last_address(&read), Some(0x1018));
    read.first_address = u64::MAX - 7;
    assert_eq!(port_last_address(&read), None);
}

#[test]
fn chunk_splits_grow_facts_in_powers_of_two_and_keep_the_execution() {
    let (program, layout, rows) = fixture();
    let whole = adapt(
        &program.bytecode,
        &program.image,
        &layout,
        program.entry_pc,
        &rows,
        &[],
    )
    .unwrap();
    assert_eq!(whole.facts.len(), 64);
    assert!(whole.facts[ROWS..]
        .iter()
        .all(|fact| *fact == whole.facts[ROWS]));
    for size in [1, 2, 3, 5, 16, ROWS] {
        let mut adapter = adapter(&program, &layout);
        for chunk in rows.chunks(size) {
            adapter.convert(chunk).unwrap();
            assert_eq!(adapter.facts.len(), adapter.rows);
            assert_eq!(
                adapter.facts.capacity(),
                adapter.rows.max(2).next_power_of_two()
            );
        }
        let execution = adapter.into_execution().unwrap();
        assert_eq!(execution.facts, whole.facts);
        assert_eq!(execution.log_K_ram, whole.log_K_ram);
    }
}

#[test]
fn the_earliest_cycle_error_is_retained_while_later_rows_are_counted() {
    let (program, layout, mut rows) = fixture();
    for cycle in [5, 20] {
        let row = rows[cycle];
        rows[cycle] = SourceTraceRow::new(
            u32::MAX,
            row.pc(),
            row.next_pc(),
            row.registers(),
            row.ram_access(),
        );
    }
    let earliest = |result: Result<_, AdapterError>| {
        matches!(result, Err(AdapterError::InstructionIndex { cycle: 5, pc, index: u32::MAX })
            if pc == ENTRY + 20)
    };
    assert!(earliest(adapt(
        &program.bytecode,
        &program.image,
        &layout,
        program.entry_pc,
        &rows,
        &[]
    )));
    let mut adapter = adapter(&program, &layout);
    let mut chunks = rows.chunks(4);
    adapter.convert(chunks.next().unwrap()).unwrap();
    assert_eq!(adapter.facts.len(), 4);
    for chunk in chunks {
        adapter.convert(chunk).unwrap();
        assert_eq!(adapter.facts.capacity(), 0);
    }
    assert_eq!(adapter.rows, ROWS);
    assert!(earliest(adapter.into_execution()));
}

#[test]
fn both_halt_words_are_rejected_as_source_rows() {
    for halt in [JOLT_SUCCESS_WORD, EBREAK_WORD] {
        let (program, layout, mut rows) = fixture_with_halt(halt);
        rows.push(SourceTraceRow::new(
            ROWS as u32,
            HALT_PC,
            HALT_PC,
            RegisterState::default(),
            RamAccess::NoOp,
        ));
        assert!(matches!(
            adapt(
                &program.bytecode,
                &program.image,
                &layout,
                ENTRY,
                &rows,
                &[]
            ),
            Err(AdapterError::HaltRow {
                cycle: ROWS,
                pc: HALT_PC
            })
        ));
    }
}

mod misaligned {
    use super::*;
    use crate::{adapt::SlowAdapter, adapt_with_second_words};
    use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout};
    use binary_jolt_isa::SecondWord;
    use jolt_riscv::{
        NormalizedOperands, RamRead, RamWrite, RegisterRead, RegisterWrite, SourceInstruction,
        SourceInstructionKind as Kind, SourceInstructionRow,
    };

    fn instruction(
        kind: Kind,
        pc: u64,
        rs1: Option<u8>,
        rs2: Option<u8>,
        rd: Option<u8>,
    ) -> SourceInstruction {
        SourceInstruction::new(
            kind,
            SourceInstructionRow {
                address: pc as usize,
                operands: NormalizedOperands {
                    rs1,
                    rs2,
                    rd,
                    imm: 0,
                },
                inline: None,
                is_compressed: false,
            },
        )
    }

    const ORIGINAL: [u8; 16] = [
        0x81, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x92, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde,
        0xf0,
    ];

    fn case(
        kind: Kind,
        width: usize,
        signed: bool,
        store: bool,
        zero: bool,
        offset: usize,
        word_index: u64,
    ) -> (Bytecode, MemoryLayout, Vec<SourceTraceRow>, Vec<SecondWord>) {
        case_with(
            kind, width, signed, store, zero, offset, word_index, ORIGINAL,
        )
    }

    /// One memory cycle at `LowestAddress + 8·word_index + offset` over the two RAM
    /// words `original`, followed by the halt.
    #[expect(clippy::too_many_arguments, reason = "one field per form parameter")]
    fn case_with(
        kind: Kind,
        width: usize,
        signed: bool,
        store: bool,
        zero: bool,
        offset: usize,
        word_index: u64,
        original: [u8; 16],
    ) -> (Bytecode, MemoryLayout, Vec<SourceTraceRow>, Vec<SecondWord>) {
        let (_, memory, _) = fixture();
        let lowest = memory.get_lowest_address();
        let layout = Layout::new_with_configuration(
            11,
            20,
            lowest,
            Configuration::RV64I.with(Addon::Zicclsm),
        )
        .unwrap();
        let rd = if zero { 0 } else { 5 };
        let bytecode = Bytecode::preprocess(
            &[
                instruction(
                    kind,
                    ENTRY,
                    Some(5),
                    store.then_some(rd),
                    (!store).then_some(rd),
                ),
                instruction(Kind::JoltSuccess, ENTRY + 4, None, None, None),
            ],
            &layout,
        )
        .unwrap();
        let address = lowest + 8 * word_index;
        let base = address + offset as u64;
        let mut after = original;
        // Aliasing the store source and its base exercises capture-before-write.
        let data = if zero { 0 } else { base };
        let result = if store {
            after[offset..offset + width].copy_from_slice(&data.to_le_bytes()[..width]);
            base
        } else {
            let mut bytes = [if signed && original[offset + width - 1] & 128 != 0 {
                255
            } else {
                0
            }; 8];
            bytes[..width].copy_from_slice(&original[offset..offset + width]);
            if zero {
                0
            } else {
                u64::from_le_bytes(bytes)
            }
        };
        let word =
            |bytes: &[u8], start| u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap());
        let registers = RegisterState {
            rs1: Some(RegisterRead {
                register: 5,
                value: base,
            }),
            rs2: store.then_some(RegisterRead {
                register: rd,
                value: data,
            }),
            rd: (!store).then_some(RegisterWrite {
                register: rd,
                pre_value: if zero { 0 } else { base },
                post_value: result,
            }),
        };
        let access = if store {
            RamAccess::Write(RamWrite {
                address,
                pre_value: word(&original, 0),
                post_value: word(&after, 0),
            })
        } else {
            RamAccess::Read(RamRead {
                address,
                value: word(&original, 0),
            })
        };
        let rows = vec![SourceTraceRow::new(0, ENTRY, ENTRY + 4, registers, access)];
        let second = (offset + width > 8)
            .then_some(SecondWord {
                row: 0,
                pre_value: word(&original, 8),
                post_value: word(&after, 8),
            })
            .into_iter()
            .collect();
        (bytecode, memory, rows, second)
    }

    #[test]
    fn misaligned_configuration_keeps_its_minimum_ram_domain_without_straddles() {
        let (bytecode, memory, rows, second) = case(Kind::LD, 8, false, false, false, 0, 0);
        let execution = adapt(&bytecode, &[], &memory, ENTRY, &rows, &second).unwrap();
        assert_eq!(execution.log_K_ram, 5);
        assert_eq!(execution.unaligned_accesses, 0);
        assert_eq!(execution.slow_path_cycles, 0);
    }

    // keep: (c) a fused straddle is one fact whose high word enters the RAM exponent; a straddling store leaves the native low word unchanged
    #[test]
    fn fused_straddle_high_word_sets_the_ram_exponent() {
        let forms = [
            (Kind::LB, 1, true, false, false),
            (Kind::LBU, 1, false, false, false),
            (Kind::LH, 2, true, false, false),
            (Kind::LHU, 2, false, false, false),
            (Kind::LW, 4, true, false, false),
            (Kind::LWU, 4, false, false, false),
            (Kind::LD, 8, false, false, false),
            (Kind::LB, 1, true, false, true),
            (Kind::LH, 2, true, false, true),
            (Kind::LW, 4, true, false, true),
            (Kind::LD, 8, false, false, true),
            (Kind::SB, 1, false, true, false),
            (Kind::SH, 2, false, true, false),
            (Kind::SW, 4, false, true, false),
            (Kind::SD, 8, false, true, false),
        ];
        for word_index in [62, 63] {
            for (kind, width, signed, store, zero) in forms {
                for offset in 0..8 {
                    let (bytecode, memory, rows, second) =
                        case(kind, width, signed, store, zero, offset, word_index);
                    let execution = adapt(&bytecode, &[], &memory, ENTRY, &rows, &second).unwrap();
                    let straddles = offset + width > 8;
                    let words = word_index + u64::from(straddles) + 1;
                    let expected = words.next_power_of_two().ilog2().max(5) as u8;
                    assert_eq!(execution.log_K_ram, expected, "{kind:?} offset={offset}");
                    assert_eq!(execution.slow_path_cycles, 0);
                    let access = (execution.facts.iter())
                        .find(|fact| fact.ram_word_index == word_index)
                        .unwrap();
                    if straddles && store {
                        assert_eq!(access.ram_post_value, access.ram_pre_value);
                    }
                }
            }
        }
    }

    // keep: (a) retained source rows replay a fused store before the following aligned load
    #[test]
    fn retained_fused_store_replays_before_an_aligned_load() {
        use crate::preprocess_with_configuration;
        use binary_jolt_prover::{key::StaticBytecode, plane::BinaryJoltWitness};
        use binary_jolt_tracer::SourceTracerBackend;
        use jolt_program::execution::{JoltProgram, TraceInputs};

        let configuration = Configuration::RV64I.with(Addon::Zicclsm);
        // auipc x5, 1; addi x7, x0, 1; sd x7, 7(x5); ld x8, 0(x5).
        let elf = build_elf64(
            &[
                0x0000_1297,
                0x0010_0393,
                0x0072_b3a3,
                0x0002_b403,
                JOLT_SUCCESS_WORD,
            ],
            &[],
            StrtabOrder::GnuLd,
        );
        let config = MemoryConfig {
            program_size: Some(4096),
            heap_size: 8192,
            ..MemoryConfig::default()
        };
        let program =
            preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
        let source = JoltProgram::from_elf_bytes_with_profile(
            elf,
            configuration.source_profile().base_isa(),
        );
        let (trace, second_words) = SourceTracerBackend::default()
            .with_misaligned_accesses(true)
            .trace_with_second_words(
                &source,
                TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), program.memory_config),
            )
            .unwrap();
        let io = &trace.device.memory_layout;
        let execution = adapt(
            &program.bytecode,
            &program.image,
            io,
            program.entry_pc,
            &trace.trace,
            &second_words,
        )
        .unwrap();
        #[cfg(feature = "emulator")]
        {
            use std::num::NonZeroUsize;
            let backend = SourceTracerBackend::default()
                .with_misaligned_accesses(true)
                .with_streaming_rows(NonZeroUsize::new(2).unwrap());
            let collected = crate::adapt::trace_fused(
                &backend,
                &source,
                TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), program.memory_config),
                &program.bytecode,
                &program.image,
                io.clone(),
                program.entry_pc,
            )
            .unwrap();
            assert_eq!(collected.trace.facts, execution.facts);
            assert_eq!(collected.trace.straddles, execution.straddles);
        }
        let layout = Layout::new_with_configuration(
            program.bytecode.log_K(),
            usize::from(execution.log_K_ram),
            program.bytecode.lowest_address(),
            configuration,
        )
        .unwrap();
        let witness = BinaryJoltWitness::from_facts_with_ports(
            layout,
            StaticBytecode::new(program.bytecode).unwrap(),
            &execution.facts,
            program.image,
            io,
            &execution.ports,
            &execution.straddles,
        )
        .unwrap();
        assert_eq!(execution.straddles.len(), 1);
        assert_eq!(witness.final_registers()[8], 0x0100_0000_0000_0000);
    }

    #[test]
    fn empty_batch_rejects_an_orphan_second_word() {
        let (bytecode, memory, _, second) = case(Kind::LD, 8, false, false, false, 1, 64);
        assert!(matches!(
            adapt_with_second_words(&bytecode, &[], &memory, ENTRY, &[], &second),
            Err(AdapterError::SecondWordOrder)
        ));
        let mut adapter =
            SlowAdapter::new(&bytecode, &[], memory, ENTRY, TraceSizing::Single).unwrap();
        adapter.convert(&[], &second).unwrap();
        assert!(matches!(
            adapter.finish(),
            Err(AdapterError::SecondWordOrder)
        ));
    }

    #[test]
    fn second_words_are_ordered_and_required_exactly_at_straddles() {
        let (bytecode, memory, rows, second) = case(Kind::LD, 8, false, false, false, 1, 64);
        assert!(matches!(
            adapt_with_second_words(&bytecode, &[], &memory, ENTRY, &rows, &[]),
            Err(AdapterError::SecondWord { cycle: 0 })
        ));
        for bad in [
            vec![second[0], second[0]],
            vec![SecondWord {
                row: rows.len() as u64,
                ..second[0]
            }],
        ] {
            assert!(matches!(
                adapt_with_second_words(&bytecode, &[], &memory, ENTRY, &rows, &bad),
                Err(AdapterError::SecondWordOrder)
            ));
        }
        let mut changed = second.clone();
        changed[0].pre_value ^= 1 << 24;
        assert!(adapt_with_second_words(&bytecode, &[], &memory, ENTRY, &rows, &changed).is_ok());
        let (bytecode, memory, rows, _) = case(Kind::LD, 8, false, false, false, 0, 64);
        assert!(matches!(
            adapt_with_second_words(&bytecode, &[], &memory, ENTRY, &rows, &second),
            Err(AdapterError::SecondWord { cycle: 0 })
        ));
    }
}

mod incremental {
    use super::*;
    use crate::adapt::IncrementalAdapter;
    use crate::{adapt_into, FactEmissionError, IncrementalError};
    use binary_jolt_arith::CycleFacts;
    use std::convert::Infallible;
    use std::io::{Error, ErrorKind};

    #[test]
    fn incremental_facts_preserve_literal_rows_and_canonical_padding_across_chunks() {
        let (program, layout, rows) = fixture();
        let mut emitted = Vec::new();
        let summary = {
            let mut sink = IncrementalAdapter::new(
                &program.bytecode,
                &program.image,
                layout,
                program.entry_pc,
                |fact| {
                    emitted.push(fact);
                    Ok::<_, FactEmissionError<Infallible>>(())
                },
            )
            .unwrap();
            for chunk in rows.chunks(3) {
                sink.convert(chunk).unwrap();
            }
            sink.finish().unwrap()
        };
        assert_eq!(summary.source_rows, ROWS);
        assert_eq!(summary.padded_rows, 64);
        assert_eq!(summary.final_pc, HALT_PC);
        assert_eq!(summary.log_K_ram, 5);
        assert_eq!(emitted.len(), 64);
        for (cycle, fact) in emitted.into_iter().enumerate() {
            let index = cycle.min(ROWS) as u32;
            assert_eq!(
                fact,
                CycleFacts {
                    bytecode_index: index,
                    next_pc: ENTRY + 4 * u64::from((index + 1).min(ROWS as u32)),
                    ..CycleFacts::default()
                }
            );
        }
    }

    #[test]
    fn incremental_empty_one_and_failed_stall_do_not_emit_unchecked_padding() {
        let (program, layout, rows) = fixture();
        let call = |rows: &[SourceTraceRow], entry_pc, emitted: &mut Vec<CycleFacts>| {
            adapt_into(
                &program.bytecode,
                &program.image,
                &layout,
                entry_pc,
                rows,
                |fact| {
                    emitted.push(fact);
                    Ok::<_, FactEmissionError<Infallible>>(())
                },
            )
        };
        let stall = CycleFacts {
            bytecode_index: ROWS as u32,
            next_pc: HALT_PC,
            ..CycleFacts::default()
        };
        let mut emitted = Vec::new();
        let summary = call(&[], HALT_PC, &mut emitted).unwrap();
        assert_eq!((summary.source_rows, summary.padded_rows), (0, 2));
        assert_eq!(summary.final_pc, HALT_PC);
        assert_eq!(emitted, [stall; 2]);
        emitted.clear();
        assert!(matches!(
            call(&[], ENTRY, &mut emitted),
            Err(IncrementalError::Adapter(AdapterError::NoStall { cycle: 0, pc })) if pc == ENTRY
        ));
        assert_eq!(emitted, [] as [CycleFacts; 0]);
        let summary = call(&rows[ROWS - 1..], HALT_PC - 4, &mut emitted).unwrap();
        assert_eq!((summary.source_rows, summary.padded_rows), (1, 2));
        assert_eq!(emitted[1], stall);
        emitted.clear();
        assert!(
            matches!(call(&rows[..1], ENTRY, &mut emitted), Err(IncrementalError::Adapter(AdapterError::NoStall { cycle: 1, pc })) if pc == ENTRY + 4)
        );
        assert_eq!(emitted.len(), 1);
    }

    #[test]
    fn incremental_unpadded_delivery_reports_the_halt_at_an_exact_boundary() {
        let (program, layout, rows) = fixture();
        for count in [2, ROWS] {
            let mut emitted = Vec::new();
            let mut sink = IncrementalAdapter::new(
                &program.bytecode,
                &program.image,
                layout.clone(),
                HALT_PC - 4 * count as u64,
                |fact| {
                    emitted.push(fact);
                    Ok::<_, FactEmissionError<Infallible>>(())
                },
            )
            .unwrap()
            .without_padding();
            sink.convert(&rows[ROWS - count..]).unwrap();
            let summary = sink.finish().unwrap();
            assert_eq!(summary.source_rows, count);
            assert_eq!(summary.final_pc, HALT_PC);
            assert_eq!(emitted.len(), count);
            assert_eq!(emitted.last().unwrap().bytecode_index, ROWS as u32 - 1);
        }
    }

    #[test]
    fn incremental_first_semantic_error_suppresses_later_delivery_but_counts_rows() {
        let (program, layout, rows) = fixture();
        let mut delivered = 0;
        let mut sink =
            IncrementalAdapter::new(&program.bytecode, &program.image, layout, ENTRY, |_| {
                delivered += 1;
                Err(FactEmissionError::Semantic(Error::other(
                    "first semantic failure",
                )))
            })
            .unwrap();
        for chunk in rows.chunks(2) {
            sink.convert(chunk).unwrap();
        }
        assert_eq!(sink.rows, ROWS);
        assert!(
            matches!(sink.finish(), Err(IncrementalError::Consumer(error)) if error.to_string() == "first semantic failure")
        );
        assert_eq!(delivered, 1);
    }

    #[test]
    fn incremental_resource_and_checked_size_failures_stop_immediately() {
        let (program, layout, rows) = fixture();
        let mut delivered = 0;
        let mut sink = IncrementalAdapter::new(
            &program.bytecode,
            &program.image,
            layout.clone(),
            ENTRY,
            |_| {
                delivered += 1;
                Err(FactEmissionError::Destination(Error::new(
                    ErrorKind::OutOfMemory,
                    "destination capacity",
                )))
            },
        )
        .unwrap();
        assert!(
            matches!(sink.convert(&rows), Err(IncrementalError::Consumer(error)) if error.kind() == ErrorKind::OutOfMemory)
        );
        drop(sink);
        assert_eq!(delivered, 1);
        let mut sink =
            IncrementalAdapter::new(&program.bytecode, &program.image, layout, ENTRY, |_| {
                Ok::<_, FactEmissionError<Infallible>>(())
            })
            .unwrap();
        sink.rows = usize::MAX;
        assert!(matches!(
            sink.convert(&rows[..1]),
            Err(IncrementalError::Adapter(AdapterError::TraceTooLarge {
                rows: usize::MAX
            }))
        ));
    }
}
