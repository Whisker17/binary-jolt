use super::*;
use binary_jolt_arith::{Addon, INSTRUCTION_BYTES};
use binary_jolt_kernels::memory::ports::RamPortId;

// keep: (c) whole stall chunks retain RAM word zero and the next chunk's actual first PC
#[test]
fn stall_chunks_match_serial_replay() {
    let layout = Layout::new(2, 5, 0).unwrap();
    let halt = decode_instruction(0x0010_0073, 0, false, &Profile::RV64I).unwrap();
    let jump = decode_instruction(0x0000_006f, 4, false, &Profile::RV64I).unwrap();
    let code = Bytecode::preprocess(&[halt, jump], &layout).unwrap();
    let mut facts = vec![CycleFacts::stall(&code, 0).unwrap(); 1 << 14];
    facts[4096].bytecode_index = code.index_of_pc(4).unwrap() as u32;
    let code = StaticBytecode::new(code).unwrap();
    let run = |threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                BinaryJoltWitness::from_facts(layout.clone(), code.clone(), &facts, vec![(0, 9)])
                    .unwrap()
            })
    };
    let serial = run(1);
    let parallel = run(4);
    for witness in [&serial, &parallel] {
        let WitnessTrace::Narrow(trace) = &witness.trace else {
            panic!("fixture uses narrow packed digits");
        };
        assert_eq!(
            CycleReader::new(witness.view(), &trace.trace).constant_tail(),
            Some(4097)
        );
    }
    assert_eq!(serial.bits(), parallel.bits());
    assert_eq!(serial.variant_cycles, parallel.variant_cycles);
    assert_eq!(parallel.cycle_words(4095).unwrap().next_pc, 4);
    assert_eq!(parallel.cycle_words(8192).unwrap().ram_read_value, 9);
    for cycle in 0..facts.len() {
        assert_eq!(
            serial.cycle_words(cycle).unwrap(),
            parallel.cycle_words(cycle).unwrap()
        );
    }
}

// keep: (b) ordered straddle replay agrees with generic replay across chunk edges
#[test]
fn dense_straddle_replay_matches_generic_ports() {
    use crate::continuation::{port_events, port_families};
    use binary_jolt_arith::{
        straddle::{Pair, StraddleCycle},
        AccessKind,
    };
    use binary_jolt_isa::PortWords;
    use binary_jolt_kernels::memory::ports::RamPortError;
    use binary_jolt_kernels::par::CycleChunks;
    use common::jolt_device::{MemoryConfig, MemoryLayout};

    let io = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..MemoryConfig::default()
    })
    .unwrap();
    let base = io.get_lowest_address();
    let configuration = Configuration::RV64I.with(Addon::Zicclsm);
    let layout = Layout::new_with_configuration(2, 5, base, configuration).unwrap();
    let source = [0x0000_0297, 0x0002_b3a3, 0x0072_b003, 0xff9f_f06f];
    let instructions = source
        .into_iter()
        .enumerate()
        .map(|(index, word)| {
            decode_instruction(word, base + 4 * index as u64, false, &Profile::RV64I)
        })
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let bytecode = StaticBytecode::new(Arc::new(
        Bytecode::preprocess(&instructions, &layout).unwrap(),
    ))
    .unwrap();
    let before = [0x8877_6655_4433_2211, 0xffee_ddcc_bbaa_9988];
    let after = [0x0077_6655_4433_2211, 0xff00_0000_0000_0000];
    let cycles = 1_usize << 13;
    let facts = (0..cycles)
        .map(|cycle| {
            if cycle == 0 {
                return CycleFacts {
                    rd_post_value: base,
                    next_pc: base + 4,
                    ..CycleFacts::default()
                };
            }
            let index = 1 + (cycle - 1) % 3;
            if index == 3 {
                return CycleFacts {
                    bytecode_index: 3,
                    next_pc: base + 4,
                    ..CycleFacts::default()
                };
            }
            let [low, _] = if cycle == 1 { before } else { after };
            CycleFacts {
                bytecode_index: index as u32,
                rs2_value: base,
                ram_pre_value: low,
                ram_post_value: low,
                next_pc: base + (index + 1) as u64 * INSTRUCTION_BYTES,
                ..CycleFacts::default()
            }
        })
        .collect::<Vec<_>>();
    let mut straddles = (1..cycles)
        .filter(|cycle| !cycle.is_multiple_of(3))
        .map(|cycle| {
            let words = if cycle == 1 { before } else { after };
            let kind = if cycle % 3 == 1 {
                AccessKind::SD
            } else {
                AccessKind::LOAD8_X0
            };
            StraddleCycle {
                cycle,
                pair: Pair { kind, offset: 7 },
                words: PortWords {
                    first_address: base,
                    pre_words: words.to_vec(),
                    xor_deltas: kind.is_store().then(|| {
                        words
                            .into_iter()
                            .zip(after)
                            .map(|(old, new)| old ^ new)
                            .collect()
                    }),
                },
            }
        })
        .collect::<Vec<_>>();
    let (_, events) = port_events(&io, 0, port_families(&[], &straddles)).unwrap();
    let generic = RamPortEvents::new(cycles, 32, events).unwrap();
    let initial_ram = || vec![(0, before[0]), (1, before[1])];
    let ordered = |straddles: &[StraddleCycle]| {
        BinaryJoltWitness::from_facts_with_ports(
            layout.clone(),
            bytecode.clone(),
            &facts,
            initial_ram(),
            &io,
            &[],
            straddles,
        )
    };
    let serial = ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            BinaryJoltWitness::replay_facts(
                layout.clone(),
                bytecode.clone(),
                &facts,
                initial_ram(),
                None,
                generic,
            )
            .unwrap()
        });
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let parallel = pool.install(|| ordered(&straddles)).unwrap();
    assert!(serial.ram_ports.records().eq(parallel.ram_ports.records()));
    assert_eq!(serial.final_ram()[..2], after);
    assert_eq!(serial.final_ram(), parallel.final_ram());
    assert_eq!(serial.final_registers(), parallel.final_registers());
    assert_eq!(serial.bits(), parallel.bits());
    assert_eq!(serial.variant_cycles, parallel.variant_cycles);
    for cycle in 0..cycles {
        assert_eq!(
            serial.cycle_words(cycle).unwrap(),
            parallel.cycle_words(cycle).unwrap()
        );
    }

    let chunk_start = CycleChunks::new(cycles.ilog2() as usize, 0)
        .unwrap()
        .chunk_len();
    straddles.swap(0, 1);
    let at_chunk_start = straddles
        .iter_mut()
        .find(|event| event.cycle == chunk_start)
        .unwrap();
    at_chunk_start.words.pre_words[1] ^= 1;
    assert!(matches!(
        pool.install(|| ordered(&straddles)),
        Err(BinaryJoltProverError::RamPortPreValue {
            cycle,
            id: RamPortId { lane: 1, .. },
            ..
        }) if cycle == chunk_start
    ));
    let missing_words = StraddleCycle {
        cycle: 0,
        pair: Pair {
            kind: AccessKind::SD,
            offset: 7,
        },
        words: PortWords {
            first_address: base,
            pre_words: Vec::new(),
            xor_deltas: Some(Vec::new()),
        },
    };
    assert!(matches!(
        ordered(&[missing_words]),
        Err(BinaryJoltProverError::RamPort(RamPortError::Straddle {
            cycle: 0
        }))
    ));
}

// keep: (a) unchecked straddle geometry has a typed ingestion result
#[cfg(feature = "test-utils")]
#[test]
fn ordered_straddle_geometry_is_checked() {
    use binary_jolt_arith::straddle::Family;
    use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortError, RamPortWord};
    use rand::{rngs::StdRng, RngCore, SeedableRng};

    let low = RamPortWord {
        id: RamPortId {
            family: Family::StraddleLoad.ram_port_id(),
            record: 0,
            port: 0,
            lane: 0,
        },
        address: 0,
        access: RamPortAccess::Read { old: Some(0) },
    };
    let high = RamPortWord {
        id: RamPortId { lane: 1, ..low.id },
        address: 1,
        ..low
    };
    let valid = [(0, low), (0, high)];
    assert!(RamPortEvents::new_straddles(1, 2, valid).is_ok());
    let store = |cycle, record| {
        [low, high].map(|word| {
            (
                cycle,
                RamPortWord {
                    id: RamPortId {
                        family: Family::StraddleStore.ram_port_id(),
                        record,
                        ..word.id
                    },
                    access: RamPortAccess::Write {
                        old: Some(0),
                        delta: 1,
                    },
                    ..word
                },
            )
        })
    };
    assert!(matches!(
        RamPortEvents::new_straddles(1, 2, store(0, 0).into_iter().chain(store(0, 1))),
        Err(RamPortError::Straddle { cycle: 0 })
    ));
    assert!(matches!(
        RamPortEvents::new_straddles(2, 2, store(1, 0).into_iter().chain(store(0, 1))),
        Err(RamPortError::Cycle {
            cycle: 0,
            cycles: 2
        })
    ));
    let unknown = [low, high].map(|word| {
        (
            0,
            RamPortWord {
                id: RamPortId {
                    family: 0,
                    ..word.id
                },
                ..word
            },
        )
    });
    assert!(matches!(
        RamPortEvents::new_straddles(1, 2, [(0, low)]),
        Err(RamPortError::Straddle { cycle: 0 })
    ));
    let [store_low, (cycle, store_high)] = store(0, 0);
    for changed in [
        unknown,
        store(0, 1),
        [
            store_low,
            (
                cycle,
                RamPortWord {
                    access: high.access,
                    ..store_high
                },
            ),
        ],
        [(0, low), (1, high)],
        [(0, low), (0, RamPortWord { address: 2, ..high })],
        [(0, low), (0, RamPortWord { id: low.id, ..high })],
        [
            (0, low),
            (
                0,
                RamPortWord {
                    access: RamPortAccess::Read { old: None },
                    ..high
                },
            ),
        ],
    ] {
        assert!(matches!(
            RamPortEvents::new_straddles(2, 3, changed),
            Err(RamPortError::Straddle { cycle: 0 })
        ));
    }
    let mut rng = StdRng::seed_from_u64(31);
    for value in [0, 1, usize::MAX]
        .into_iter()
        .chain((0..64).map(|_| rng.next_u64() as usize))
    {
        let shifted = [(value, low), (value, high)];
        assert!(matches!(
            RamPortEvents::new_straddles(value, 2, shifted),
            Err(RamPortError::Cycle { cycle, cycles }) if cycle == value && cycles == value
        ));
        let shifted = [
            (0, low),
            (
                0,
                RamPortWord {
                    address: value,
                    ..high
                },
            ),
        ];
        assert!(RamPortEvents::new_straddles(1, value, shifted).is_err());
    }
}

#[test]
fn parallel_fact_generation_keeps_counts_and_first_fault_across_chunks() {
    let layout = Layout::new(1, 5, 0).unwrap();
    let instruction = decode_instruction(0x0000_006f, 0, false, &Profile::RV64I).unwrap();
    let bytecode = Arc::new(Bytecode::preprocess(&[instruction], &layout).unwrap());
    let facts = vec![CycleFacts::default(); 1 << 16];
    for threads in [1, 12] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let witness = pool
            .install(|| {
                BinaryJoltWitness::from_facts(
                    layout.clone(),
                    StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                    &facts,
                    vec![],
                )
            })
            .unwrap();
        assert_eq!(
            witness.variant_cycles[Variant::JAL_X0.index()],
            facts.len() as u64
        );
        assert_eq!(
            witness.variant_cycles.iter().sum::<u64>(),
            facts.len() as u64
        );
        assert!((0..facts.len())
            .all(|cycle| witness.cycle_words(cycle).unwrap() == CycleWords::default()));
        let WitnessTrace::Narrow(narrow) = &witness.trace else {
            panic!("narrow layout")
        };
        let trace = narrow.trace.as_slice();
        let packed = trace.fields();
        for (cycle, (bits, &digits)) in witness.bits.iter().zip(trace.digits()).enumerate() {
            assert_eq!(*bits, [0; 4]);
            assert_eq!(
                packed.read(packed.fields().variant(), digits),
                Variant::JAL_X0.index() as u64
            );
            assert_eq!(trace.word(TraceLayout::inc_word(), cycle), Some(0));
        }
        let mut changed = facts.clone();
        changed[8197].bytecode_index = u32::MAX;
        changed[4107].bytecode_index = u32::MAX;
        let result = pool.install(|| {
            BinaryJoltWitness::from_facts(
                layout.clone(),
                StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                &changed,
                vec![],
            )
        });
        assert!(
            matches!(result, Err(BinaryJoltProverError::InvalidBytecode { cycle: 4107, index }) if index == u64::from(u32::MAX))
        );
        let load = decode_instruction(0x0000_3083, 0, false, &Profile::RV64I).unwrap();
        let load_bytecode = Arc::new(Bytecode::preprocess(&[load], &layout).unwrap());
        let mut accesses = facts.clone();
        accesses[8197].ram_word_index = 2;
        accesses[4107].ram_word_index = 1;
        let result = pool.install(|| {
            BinaryJoltWitness::from_facts(
                layout.clone(),
                StaticBytecode::new(load_bytecode).unwrap(),
                &accesses,
                vec![],
            )
        });
        assert!(matches!(
            result,
            Err(BinaryJoltProverError::Cycle(CycleError {
                cycle: 4107,
                error: WitnessError::RamWordIndexMismatch {
                    expected: 0,
                    found: 1
                },
            }))
        ));
        changed[513].rd_pre_value = 1;
        let result = pool.install(|| {
            BinaryJoltWitness::from_facts(
                layout.clone(),
                StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                &changed,
                vec![],
            )
        });
        assert!(matches!(
            result,
            Err(BinaryJoltProverError::FactMismatch {
                cycle: 513,
                field: FactField::RdPreValue,
                expected: 0,
                found: 1
            })
        ));
    }
}

#[test]
fn chunk_entry_reads_preserve_first_fault_and_literal_xor_state() {
    let layout = Layout::new(3, 5, 0).unwrap();
    let instructions: Vec<_> = [
        0x0000_006f,
        0x0000_00b7,
        0x0000_8113,
        0x0010_3023,
        0x0000_3183,
    ]
    .into_iter()
    .enumerate()
    .map(|(index, word)| {
        decode_instruction(word, 4 * index as u64, false, &Profile::RV64I).unwrap()
    })
    .collect();
    let bytecode = Arc::new(Bytecode::preprocess(&instructions, &layout).unwrap());
    for threads in [1, 12] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for writer in [4093, 4095] {
            let mut facts = vec![CycleFacts::default(); 1 << 14];
            facts[writer] = CycleFacts {
                bytecode_index: 1,
                rd_post_value: 5,
                ..CycleFacts::default()
            };
            facts[4094] = CycleFacts {
                bytecode_index: 3,
                rd_pre_value: if writer == 4093 { 5 } else { 0 },
                rd_post_value: if writer == 4093 { 5 } else { 0 },
                ram_pre_value: 9,
                ram_post_value: 7,
                ..CycleFacts::default()
            };
            facts[4096] = CycleFacts {
                bytecode_index: 2,
                rs1_value: 5,
                rd_post_value: 5,
                ..CycleFacts::default()
            };
            facts[8192] = CycleFacts {
                bytecode_index: 4,
                ram_pre_value: 7,
                rd_post_value: 7,
                ..CycleFacts::default()
            };
            let witness = pool
                .install(|| {
                    BinaryJoltWitness::from_facts(
                        layout.clone(),
                        StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                        &facts,
                        vec![(0, 9), (1, 11)],
                    )
                })
                .unwrap();
            assert_eq!(witness.cycle_words(4096).unwrap().rs1_value, 5);
            assert_eq!(witness.cycle_words(4094).unwrap().ram_read_value, 9);
            assert_eq!(witness.cycle_words(4095).unwrap().ram_read_value, 7);
            assert_eq!(witness.cycle_words(8192).unwrap().ram_read_value, 7);
            assert_eq!(witness.cycle_words(8193).unwrap().rd_pre_value, 0);
            assert_eq!(witness.final_ram[0], 7);
            assert_eq!(witness.final_ram[1], 11);
            assert_eq!(witness.cycle_words(4095).unwrap().next_pc, 8);
            for (cycle, field, expected, found) in [
                (4096, FactField::Rs1Value, 5, 6),
                (8192, FactField::RamPreValue, 7, 8),
            ] {
                let mut changed = facts.clone();
                changed[16383].bytecode_index = u32::MAX;
                match field {
                    FactField::Rs1Value => changed[cycle].rs1_value = found,
                    FactField::RamPreValue => changed[cycle].ram_pre_value = found,
                    _ => unreachable!(),
                }
                let result = pool.install(|| {
                    BinaryJoltWitness::from_facts(
                        layout.clone(),
                        StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                        &changed,
                        vec![(0, 9), (1, 11)],
                    )
                });
                assert!(
                    matches!(result, Err(BinaryJoltProverError::FactMismatch { cycle: actual_cycle, field: actual_field, expected: actual_expected, found: actual_found }) if (actual_cycle, actual_field, actual_expected, actual_found) == (cycle, field, expected, found))
                );
            }
        }
        let mut bits = vec![[0; 4]; 1 << 14];
        for (cycle, index, inc) in [(4093, 1, 5), (4094, 3, 14), (4096, 2, 5), (8192, 4, 7)] {
            layout
                .write_bytecode_index(&mut bits[cycle], index)
                .unwrap();
            bits[cycle][0] = inc;
        }
        bits[8][0] = 3;
        layout.write_ram_index(&mut bits[4097], 1).unwrap();
        let witness = pool
            .install(|| {
                BinaryJoltWitness::from_bits(
                    layout.clone(),
                    StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                    bits.into(),
                    vec![(0, 9), (1, 11)],
                    0,
                )
            })
            .unwrap();
        assert_eq!(witness.cycle_words(9).unwrap().rd_pre_value, 3);
        assert_eq!(witness.cycle_words(4096).unwrap().rs1_value, 5);
        assert_eq!(witness.cycle_words(4097).unwrap().ram_read_value, 11);
        assert_eq!(witness.cycle_words(8192).unwrap().ram_read_value, 7);
        assert_eq!(witness.final_ram[0], 7);
        assert_eq!(witness.final_ram[1], 11);
    }
}

#[test]
fn sparse_ram_writer_at_chunk_boundary_keeps_first_fault() {
    let layout = Layout::new(2, 5, 0).unwrap();
    let instructions: Vec<_> = [0x0000_006f, 0x0000_3423, 0x0080_3183]
        .into_iter()
        .enumerate()
        .map(|(index, word)| {
            decode_instruction(word, 4 * index as u64, false, &Profile::RV64I).unwrap()
        })
        .collect();
    let bytecode = Arc::new(Bytecode::preprocess(&instructions, &layout).unwrap());
    for threads in [1, 12] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut facts = vec![CycleFacts::default(); 1 << 14];
        facts[4095] = CycleFacts {
            bytecode_index: 1,
            ram_word_index: 1,
            ram_pre_value: 11,
            ram_post_value: 7,
            ..CycleFacts::default()
        };
        facts[4096] = CycleFacts {
            bytecode_index: 2,
            ram_word_index: 1,
            ram_pre_value: 7,
            rd_post_value: 7,
            ..CycleFacts::default()
        };
        let witness = pool
            .install(|| {
                BinaryJoltWitness::from_facts(
                    layout.clone(),
                    StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                    &facts,
                    vec![(0, 9), (1, 11)],
                )
            })
            .unwrap();
        assert_eq!(witness.cycle_words(4095).unwrap().ram_read_value, 11);
        assert_eq!(witness.cycle_words(4096).unwrap().ram_read_value, 7);
        assert_eq!(witness.cycle_words(4097).unwrap().ram_read_value, 9);
        assert_eq!(witness.final_ram[..2], [9, 7]);
        facts[4096].ram_pre_value = 8;
        facts[16383].bytecode_index = u32::MAX;
        let result = pool.install(|| {
            BinaryJoltWitness::from_facts(
                layout.clone(),
                StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                &facts,
                vec![(0, 9), (1, 11)],
            )
        });
        assert!(matches!(
            result,
            Err(BinaryJoltProverError::FactMismatch {
                cycle: 4096,
                field: FactField::RamPreValue,
                expected: 7,
                found: 8
            })
        ));
    }
}
