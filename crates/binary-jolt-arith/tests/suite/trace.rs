#![expect(
    clippy::unwrap_used,
    reason = "test fixtures require successful construction"
)]

use std::collections::BTreeMap;

use binary_jolt_arith::{
    BaseWords, BitsBuilder, BitsRow, BytecodeRow, Chunk, Configuration, CycleFacts, LaneWitness,
    Layout, Variant, Words,
};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::cells::flip_bit;
use super::common::{
    fixtures::{Fixture, FIXTURES},
    harness,
    replay::{self, State},
};
use super::configurations::TEST_CONFIGURATIONS;

fn setup(f: &Fixture) -> (Layout, Vec<(u64, u32)>, State) {
    let layout = Layout::new(f.layout.0, f.layout.1, f.layout.2).unwrap();
    let program = f
        .words
        .iter()
        .enumerate()
        .map(|(i, &word)| (f.entry + 4 * i as u64, word))
        .collect();
    let mut state = State {
        pc: f.entry,
        registers: [0; 32],
        ram: BTreeMap::from([(0, 0x8877_6655_4433_2211)]),
    };
    for &(r, v) in f.registers {
        state.registers[r] = v;
    }
    (layout, program, state)
}
fn one_hot(layout: &Layout, bits: &BitsRow) -> bool {
    layout.chunks().all(|c| c.full(bits).is_power_of_two())
}
fn free_column(layout: &Layout, row: &BytecodeRow, fact: &CycleFacts, column: usize) -> bool {
    let in_chunk = |c: Chunk| {
        (usize::from(c.start())..usize::from(c.start()) + c.indicators()).contains(&column)
    };
    let variant = row.variant.unwrap();
    let access = variant.access().is_some();
    let keys_equal = fact.rs1_value == (fact.rs2_value ^ row.imm);
    let pos_free =
        variant.shift().is_none() && !access && (variant.key_kind().is_none() || keys_equal);
    let [low, high] = layout.pos_ra();
    (!access && layout.ram_ra().iter().copied().any(in_chunk))
        || (pos_free && (in_chunk(low) || in_chunk(high)))
        || (access && in_chunk(high))
        || (column == layout.keys_differ() && variant.key_kind().is_none())
        || (column == layout.should_branch() && variant.branch().is_none())
        || (column == layout.jalr_low_bit() && !matches!(variant, Variant::JALR | Variant::JALR_X0))
        || column >= layout.used_columns()
}

fn whole_traces(configuration: Configuration) {
    let mut seen = [false; 44];
    for fixture in &FIXTURES {
        let (_, program, initial) = setup(fixture);
        let layout = Layout::new_with_configuration(
            if configuration.zicclsm() {
                fixture.layout.0.max(11)
            } else {
                fixture.layout.0
            },
            fixture.layout.1,
            fixture.layout.2,
            configuration,
        )
        .unwrap();
        let bytecode = harness::bytecode(&program, &layout);
        let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
        let mut machine = harness::machine(&program, &layout, &initial);
        let mut facts = Vec::new();
        let mut expected = Vec::new();
        let mut ram = initial.ram.clone();
        for _ in 0..fixture.cycles {
            let record = machine.step().unwrap();
            let index = bytecode.index_of_pc(record.pc).unwrap();
            let variant = bytecode.rows()[index].variant.unwrap();
            seen[variant.index()] = true;
            facts.push(harness::facts(&record, index));
            if let Some(access) = record.access {
                if access.is_store {
                    if access.word_after == 0 {
                        let _ = ram.remove(&access.word_index);
                    } else {
                        let _ = ram.insert(access.word_index, access.word_after);
                    }
                }
            }
            expected.push(State {
                pc: machine.pc(),
                registers: *machine.registers(),
                ram: ram.clone(),
            });
        }
        machine.run(0).unwrap();
        let mut bits = vec![[0; 4]; facts.len()];
        builder.fill(&facts, &mut bits).unwrap();
        let honest = replay::replay(&layout, &bytecode, &bits, &initial, machine.pc()).unwrap();
        assert_eq!(honest.cycles, expected);
        for cycle in 0..bits.len() {
            let variant = bytecode.rows()[facts[cycle].bytecode_index as usize]
                .variant
                .unwrap();
            if variant.key_kind().is_none() {
                // The builder clears KeysDiffer even where the lane leaves it free.
                let key = layout.keys_differ();
                assert_eq!(bits[cycle][key / 64] & (1 << (key % 64)), 0);
            }
            for column in 0..256 {
                flip_bit(&mut bits[cycle], column);
                let accepted = replay::replay(&layout, &bytecode, &bits, &initial, machine.pc());
                let free = free_column(
                    &layout,
                    &bytecode.rows()[facts[cycle].bytecode_index as usize],
                    &facts[cycle],
                    column,
                ) && one_hot(&layout, &bits[cycle]);
                assert_eq!(
                    accepted.is_ok(),
                    free,
                    "{variant:?} cycle={cycle} column={column}"
                );
                if let Ok(trace) = accepted {
                    assert_eq!(
                        trace.cycles, expected,
                        "{variant:?} cycle={cycle} column={column}"
                    );
                }
                flip_bit(&mut bits[cycle], column);
            }
        }
    }
    assert!(seen.into_iter().all(|v| v));
}

fn honest_corpus(configuration: Configuration) {
    let mut rng = ChaCha8Rng::seed_from_u64(0x636f_7270_7573);
    let mut seen = [false; 44];
    let mut count = 0;
    for (bc, ram, lowest) in [
        (6, 1, 0),
        (6, 3, 0x1000),
        (7, 5, 0x8000),
        (8, 7, 0x8000_0000),
        (6, 20, 0x7fff_0000),
        (7, 23, 0x1_0000_0000),
    ] {
        let bc = if configuration.zicclsm() { bc + 5 } else { bc };
        let layout = Layout::new_with_configuration(bc, ram, lowest, configuration).unwrap();
        for round in 0..300 {
            for f in &FIXTURES {
                let (_, mut program, mut initial) = setup(f);
                initial.ram = BTreeMap::from([(0, rng.next_u64())]);
                if f.words.len() > 3 {
                    initial.registers[1] = rng.next_u64();
                    initial.registers[2] = rng.next_u64();
                    initial.registers[4] = lowest;
                }
                if round % 2 == 1 && f.words.len() > 3 {
                    for (_, word) in &mut program {
                        if matches!(*word & 0x7f, 0x13 | 0x1b | 0x33 | 0x3b | 0x37 | 0x17 | 0x03) {
                            *word &= !(31 << 7);
                        }
                    }
                }
                let bytecode = harness::bytecode(&program, &layout);
                let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
                let mut machine = harness::machine(&program, &layout, &initial);
                for _ in 0..f.cycles {
                    let record = machine.step().unwrap();
                    let index = bytecode.index_of_pc(record.pc).unwrap();
                    let facts = harness::facts(&record, index);
                    let produced = builder.bits_row_with_advice(&facts, 0).unwrap();
                    assert_eq!(produced.integer_advice, None);
                    let bits = produced.bits;
                    let row = &bytecode.rows()[index];
                    seen[row.variant.unwrap().index()] = true;
                    let words = Words::compute(&layout, row, &BaseWords::from_facts(&facts), &bits);
                    layout.check_one_hot(&bits).unwrap();
                    let lane = LaneWitness::assemble(&words);
                    assert_eq!(
                        lane.lane_values().check(),
                        Ok(()),
                        "{:?} {facts:?}",
                        row.variant
                    );
                    assert_eq!(lane.lane_source_violations(), 0, "{:?}", row.variant);
                    count += 1;
                }
                machine.run(0).unwrap();
            }
        }
    }
    assert!(count >= 100_000, "{count}");
    assert!(seen.into_iter().all(|v| v));
}

// keep: (e) trace checker rejects mutations of committed trace bits
#[test]
fn literal_whole_traces_and_every_committed_bit() {
    for configuration in TEST_CONFIGURATIONS {
        whole_traces(configuration);
    }
}

// keep: (c) honest traces against independent replay across layouts
#[test]
fn honest_oracle_corpus_over_six_layouts() {
    for configuration in TEST_CONFIGURATIONS {
        honest_corpus(configuration);
    }
}
