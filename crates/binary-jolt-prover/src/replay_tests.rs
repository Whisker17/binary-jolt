#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "malformed fixtures fail their tests"
)]

use crate::error::{BinaryJoltProverError, FactField};
use crate::key::StaticBytecode;
use crate::plane::{BinaryJoltWitness, WitnessTrace};
use binary_jolt_arith::{Bytecode, CycleFacts, Layout, Variant};
use binary_jolt_isa::{decode_instruction, Profile};
use binary_jolt_kernels::source::layout::TraceLayout;
use rayon::ThreadPoolBuilder;
use std::sync::Arc;

fn narrow_store_bytecode() -> (Layout, Arc<Bytecode>) {
    let layout = Layout::new(2, 5, 0).unwrap();
    let instructions: Vec<_> = [0x0000_006f, 0x0000_0423, 0x0000_1523, 0x0080_3183]
        .into_iter()
        .enumerate()
        .map(|(index, word)| {
            decode_instruction(word, 4 * index as u64, false, &Profile::RV64I).unwrap()
        })
        .collect();
    let bytecode = Arc::new(Bytecode::preprocess(&instructions, &layout).unwrap());
    (layout, bytecode)
}

fn assert_narrow_store_literals(
    witness: &BinaryJoltWitness,
    byte_store: usize,
    halfword_store: usize,
    loads: &[usize],
) {
    assert_eq!(
        witness.cycle_words(byte_store).unwrap().ram_read_value,
        0x8877_6655_4433_2211
    );
    assert_eq!(
        witness.cycle_words(halfword_store).unwrap().ram_read_value,
        0x8877_6655_4433_2201
    );
    assert_eq!(
        witness
            .cycle_words(byte_store)
            .unwrap()
            .ram_read_value
            .to_le_bytes(),
        [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]
    );
    assert_eq!(
        witness
            .cycle_words(halfword_store)
            .unwrap()
            .ram_read_value
            .to_le_bytes(),
        [0x01, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]
    );
    for &cycle in loads {
        assert_eq!(
            witness.cycle_words(cycle).unwrap().ram_read_value,
            0x8877_6655_4411_2201
        );
        assert_eq!(
            witness
                .cycle_words(cycle)
                .unwrap()
                .ram_read_value
                .to_le_bytes(),
            [0x01, 0x22, 0x11, 0x44, 0x55, 0x66, 0x77, 0x88]
        );
    }
    let mut expected_ram = vec![0; 32];
    expected_ram[1] = 0x8877_6655_4411_2201;
    assert_eq!(witness.final_ram.as_slice(), expected_ram.as_slice());
    assert_eq!(witness.variant_cycles[Variant::SB.index()], 1);
    assert_eq!(witness.variant_cycles[Variant::SH.index()], 1);
    assert_eq!(
        witness.variant_cycles[Variant::LD.index()],
        loads.len() as u64
    );
    assert_eq!(
        witness.variant_cycles[Variant::JAL_X0.index()],
        8190 - loads.len() as u64
    );
    assert_eq!(witness.variant_cycles.iter().sum::<u64>(), 8192);
    let WitnessTrace::Narrow(narrow) = &witness.trace else {
        panic!("narrow layout")
    };
    let trace = narrow.trace.as_slice();
    let packed = trace.fields();
    let pos = packed.fields().pos_fields()[0];
    assert_eq!(trace.word(TraceLayout::inc_word(), byte_store), Some(0x10));
    assert_eq!(
        trace.word(TraceLayout::inc_word(), halfword_store),
        Some(0x0022_0000)
    );
    assert_eq!(packed.read(pos, trace.digits()[byte_store]), 0);
    assert_eq!(packed.read(pos, trace.digits()[halfword_store]), 2);
    assert_eq!(witness.cycle_words(byte_store).unwrap().next_pc, 8);
    assert_eq!(witness.cycle_words(halfword_store).unwrap().next_pc, 12);
    assert_eq!(witness.cycle_words(8191).unwrap().next_pc, 0);
}

#[test]
fn adjacent_chunk_narrow_stores_preserve_literal_whole_words() {
    let (layout, bytecode) = narrow_store_bytecode();
    for threads in [1, 12] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut bits = vec![[0; 4]; 8192];
        for (cycle, index, inc, pos) in [
            (4095, 1, 0x10, 0),
            (4096, 2, 0x0022_0000, 2),
            (4097, 3, 0x8877_6655_4411_2201, 0),
        ] {
            layout
                .write_bytecode_index(&mut bits[cycle], index)
                .unwrap();
            layout.write_ram_index(&mut bits[cycle], 1).unwrap();
            layout.write_pos(&mut bits[cycle], pos).unwrap();
            bits[cycle][0] = inc;
        }
        let witness = pool
            .install(|| {
                BinaryJoltWitness::from_bits(
                    layout.clone(),
                    StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                    bits.into(),
                    vec![(1, 0x8877_6655_4433_2211)],
                    0,
                )
            })
            .unwrap();
        assert_narrow_store_literals(&witness, 4095, 4096, &[4097]);
        assert_eq!(witness.cycle_words(4094).unwrap().next_pc, 4);
        assert_eq!(witness.cycle_words(4097).unwrap().next_pc, 0);
        assert_eq!(witness.cycle_words(4098).unwrap().rd_pre_value, 0);

        let mut facts = vec![CycleFacts::default(); 8192];
        facts[4095] = CycleFacts {
            bytecode_index: 1,
            ram_word_index: 1,
            ram_pre_value: 0x8877_6655_4433_2211,
            ram_post_value: 0x8877_6655_4433_2201,
            next_pc: 8,
            ..CycleFacts::default()
        };
        facts[4096] = CycleFacts {
            bytecode_index: 2,
            ram_word_index: 1,
            ram_pre_value: 0x8877_6655_4433_2201,
            ram_post_value: 0x8877_6655_4411_2201,
            next_pc: 12,
            ..CycleFacts::default()
        };
        facts[4097] = CycleFacts {
            bytecode_index: 3,
            ram_word_index: 1,
            ram_pre_value: 0x8877_6655_4411_2201,
            rd_post_value: 0x8877_6655_4411_2201,
            ..CycleFacts::default()
        };
        let witness = pool
            .install(|| {
                BinaryJoltWitness::from_facts(
                    layout.clone(),
                    StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                    &facts,
                    vec![(1, 0x8877_6655_4433_2211)],
                )
            })
            .unwrap();
        assert_narrow_store_literals(&witness, 4095, 4096, &[4097]);
        assert_eq!(witness.cycle_words(4094).unwrap().next_pc, 4);
        assert_eq!(witness.cycle_words(4097).unwrap().next_pc, 0);
        facts[4096].ram_pre_value = 0x8877_6655_4433_2211;
        facts[8191].bytecode_index = u32::MAX;
        let result = pool.install(|| {
            BinaryJoltWitness::from_facts(
                layout.clone(),
                StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                &facts,
                vec![(1, 0x8877_6655_4433_2211)],
            )
        });
        assert!(matches!(
            result,
            Err(BinaryJoltProverError::FactMismatch {
                cycle: 4096,
                field: FactField::RamPreValue,
                expected: 0x8877_6655_4433_2201,
                found: 0x8877_6655_4433_2211,
            })
        ));
    }
}

#[test]
fn repeated_chunk_stores_accumulate_literal_xor_deltas() {
    let (layout, bytecode) = narrow_store_bytecode();
    for threads in [1, 12] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut bits = vec![[0; 4]; 8192];
        for (cycle, index, inc, pos) in [
            (100, 1, 0x10, 0),
            (101, 2, 0x0022_0000, 2),
            (102, 3, 0x8877_6655_4411_2201, 0),
            (4097, 3, 0, 0),
        ] {
            layout
                .write_bytecode_index(&mut bits[cycle], index)
                .unwrap();
            layout.write_ram_index(&mut bits[cycle], 1).unwrap();
            layout.write_pos(&mut bits[cycle], pos).unwrap();
            bits[cycle][0] = inc;
        }
        let witness = pool
            .install(|| {
                BinaryJoltWitness::from_bits(
                    layout.clone(),
                    StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                    bits.into(),
                    vec![(1, 0x8877_6655_4433_2211)],
                    0,
                )
            })
            .unwrap();
        assert_narrow_store_literals(&witness, 100, 101, &[102, 4097]);
        assert_eq!(witness.cycle_words(4095).unwrap().next_pc, 0);
        assert_eq!(witness.cycle_words(4096).unwrap().next_pc, 12);
        assert_eq!(
            witness.cycle_words(4097).unwrap().rd_pre_value,
            0x8877_6655_4411_2201
        );

        let mut facts = vec![CycleFacts::default(); 8192];
        facts[100] = CycleFacts {
            bytecode_index: 1,
            ram_word_index: 1,
            ram_pre_value: 0x8877_6655_4433_2211,
            ram_post_value: 0x8877_6655_4433_2201,
            next_pc: 8,
            ..CycleFacts::default()
        };
        facts[101] = CycleFacts {
            bytecode_index: 2,
            ram_word_index: 1,
            ram_pre_value: 0x8877_6655_4433_2201,
            ram_post_value: 0x8877_6655_4411_2201,
            next_pc: 12,
            ..CycleFacts::default()
        };
        facts[102] = CycleFacts {
            bytecode_index: 3,
            ram_word_index: 1,
            ram_pre_value: 0x8877_6655_4411_2201,
            rd_post_value: 0x8877_6655_4411_2201,
            ..CycleFacts::default()
        };
        facts[4097] = CycleFacts {
            bytecode_index: 3,
            ram_word_index: 1,
            ram_pre_value: 0x8877_6655_4411_2201,
            rd_pre_value: 0x8877_6655_4411_2201,
            rd_post_value: 0x8877_6655_4411_2201,
            ..CycleFacts::default()
        };
        let witness = pool
            .install(|| {
                BinaryJoltWitness::from_facts(
                    layout.clone(),
                    StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                    &facts,
                    vec![(1, 0x8877_6655_4433_2211)],
                )
            })
            .unwrap();
        assert_narrow_store_literals(&witness, 100, 101, &[102, 4097]);
        assert_eq!(witness.cycle_words(4095).unwrap().next_pc, 0);
        assert_eq!(witness.cycle_words(4096).unwrap().next_pc, 12);
        assert_eq!(
            witness.cycle_words(4097).unwrap().rd_pre_value,
            0x8877_6655_4411_2201
        );
        facts[4097].ram_pre_value = 0x8877_6655_4411_2211;
        facts[8191].bytecode_index = u32::MAX;
        let result = pool.install(|| {
            BinaryJoltWitness::from_facts(
                layout.clone(),
                StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
                &facts,
                vec![(1, 0x8877_6655_4433_2211)],
            )
        });
        assert!(matches!(
            result,
            Err(BinaryJoltProverError::FactMismatch {
                cycle: 4097,
                field: FactField::RamPreValue,
                expected: 0x8877_6655_4411_2201,
                found: 0x8877_6655_4411_2211,
            })
        ));
    }
}

#[test]
fn wide_digit_fields_round_trip_high_indices_flags_and_variant() {
    use binary_jolt_arith::decode::SourceParts;
    let layout = TraceLayout::new(&Layout::new(24, 32, 0).unwrap());
    let packed = layout.fields().packed::<u128>().unwrap();
    let fields = packed.fields();
    let parts = SourceParts {
        inc: 0x8000_0000_0000_0001,
        ram_index: (1 << 31) | 0x1234_5678,
        pos: 45,
        keys_differ: true,
        should_branch: true,
        jalr_low_bit: true,
    };
    let index = (1 << 23) | 0x12345;
    let digits = packed.packer().pack(index, Variant::JALR, &parts).unwrap();
    assert_eq!(packed.read(fields.bytecode_index(), digits), index);
    assert_eq!(packed.read(fields.ram_index(), digits), parts.ram_index);
    assert_eq!(packed.read(fields.pos_fields()[0], digits), 5);
    assert_eq!(packed.read(fields.pos_fields()[1], digits), 5);
    assert_eq!(packed.read(fields.keys_differ(), digits), 1);
    assert_eq!(packed.read(fields.should_branch(), digits), 1);
    assert_eq!(packed.read(fields.jalr_low_bit(), digits), 1);
    assert_eq!(
        packed.read(fields.variant(), digits),
        Variant::JALR.index() as u64
    );
}

#[test]
fn literal_cycle_bytecode_index_reads_every_chunk_of_one_sheet() {
    use binary_jolt_arith::decode::SourceParts;
    // Balanced (24, 24) bytecode chunks [4, 4, 4, 3, 3, 3, 3]: the top chunk
    // holds index bits 21..24.
    let layout = Layout::new(24, 24, 0).unwrap();
    assert_eq!(layout.log_sheets(), 0);
    let index = 0x9a_bcde;
    let mut bits = [[0; 4]];
    layout.write_bytecode_index(&mut bits[0], index).unwrap();
    bits[0][0] = 0x1234;
    let (found, parts) = SourceParts::from_checked_bits(&layout, |sheet| &bits[sheet]).unwrap();
    assert_eq!(found, index);
    assert_eq!(parts.inc, 0x1234);
    let top = *layout.bytecode_ra().last().unwrap();
    assert_eq!(top.bits(), 3);
    top.write_digit(&mut bits[0], 0).unwrap();
    let (without_high_digit, _) =
        SourceParts::from_checked_bits(&layout, |sheet| &bits[sheet]).unwrap();
    assert_eq!(without_high_digit, index & ((1 << 21) - 1));
}

// keep: (a) generated replay retains integer records exactly when M is enabled
#[cfg(feature = "test-utils")]
#[test]
fn replay_keeps_integer_records_exactly_for_m_configurations() {
    use binary_jolt_arith::{Addon, Configuration};

    let worker = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    for configuration in Configuration::ALL
        .into_iter()
        .flat_map(|base| [base, base.with(Addon::Xbigint)])
    {
        let layout = Layout::new_with_configuration(11, 5, 0, configuration).unwrap();
        let instruction =
            decode_instruction(0x0000_006f, 0, false, &configuration.source_profile()).unwrap();
        let bytecode = Bytecode::preprocess(&[instruction], &layout).unwrap();
        let facts = [CycleFacts {
            bytecode_index: bytecode.index_of_pc(0).unwrap() as u32,
            ..CycleFacts::default()
        }; 2];
        let bytecode = StaticBytecode::new(bytecode).unwrap();
        let keeps_integer_records = || {
            BinaryJoltWitness::from_facts(layout.clone(), bytecode.clone(), &facts, Vec::new())
                .unwrap()
                .integer_records()
                .is_some()
        };
        assert_eq!(
            keeps_integer_records(),
            configuration.m(),
            "{configuration}"
        );
        assert_eq!(
            worker.install(keeps_integer_records),
            configuration.m(),
            "{configuration}"
        );
    }
}
