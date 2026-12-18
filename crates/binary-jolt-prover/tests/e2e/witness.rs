//! Witness ownership, replayed facts and public output contracts.

use crate::{execute::run_in_pool, support};

#[path = "../support/base_word.rs"]
mod base_word;
use base_word::{base_word_with_lift, BaseWord};
#[path = "router_batches.rs"]
mod router_batches;
#[path = "witness/routes.rs"]
mod routes;

use binary_jolt_arith::{BitsRow, CycleFacts, Layout};
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::{
    commitment::transparent::TransparentBits,
    error::{BinaryJoltProverError, FactField},
    plane::BinaryJoltWitness,
    prover::ProverPreprocessing,
};
use binary_jolt_verifier::points::WordLift;
use binary_jolt_verifier::program::MachineConfig;
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_field::{One, Zero, F128};
use std::sync::Arc;
use support::replay::State;

/// Gives this integration test process a one GiB budget per allocation, so
/// allocation-failure tests do not depend on host RAM or overcommit policy.
mod ram_allocation_limit {
    use std::alloc::{GlobalAlloc, Layout, System};

    const MAX_ALLOCATION_BYTES: usize = 1 << 30;

    struct Limited;

    // SAFETY: rejected allocations return null; every admitted allocation and
    // deallocation forwards the caller's unchanged layout and pointer to System.
    // The default zeroed and realloc implementations also pass through alloc.
    unsafe impl GlobalAlloc for Limited {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if layout.size() > MAX_ALLOCATION_BYTES {
                return std::ptr::null_mut();
            }
            // SAFETY: the caller supplies the valid layout required by System.
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: ptr and layout are forwarded unchanged from the caller.
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: Limited = Limited;
}

/// Synthetic rows over the counting loop's bytecode and memory.
fn synthetic() -> BinaryJoltWitness {
    let (statement, _, source) = support::counting_loop();
    BinaryJoltWitness::synthetic(
        0x0641_0b17,
        source.layout().clone(),
        StaticBytecode::new(Arc::clone(source.bytecode())).unwrap(),
        &statement.device.memory_layout,
        source.initial_ram().to_vec(),
        5,
    )
    .unwrap()
}

/// The counting loop's witness rebuilt from `facts`.
fn rebuild(
    witness: &BinaryJoltWitness,
    facts: &[CycleFacts],
) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
    BinaryJoltWitness::from_facts(
        witness.layout().clone(),
        StaticBytecode::new(Arc::clone(witness.bytecode())).unwrap(),
        facts,
        witness.initial_ram().to_vec(),
    )
}

fn assert_mismatch(
    result: Result<BinaryJoltWitness, BinaryJoltProverError>,
    (cycle, field, expected): (usize, FactField, u64),
) {
    assert!(matches!(result, Err(BinaryJoltProverError::FactMismatch {
            cycle: found_cycle, field: found_field, expected: found_expected, found,
        }) if found_cycle == cycle && found_field == field
            && found_expected == expected && found == expected ^ 1));
}

#[test]
fn facts_match_the_arithmetisation_replay_and_keep_nonaccess_ram_reads() {
    let (_, _, witness) = support::counting_loop();
    let facts = support::counting_loop_facts();
    let rebuilt = rebuild(&witness, &facts).unwrap();
    let initial = State {
        pc: RAM_START_ADDRESS,
        ram: witness.initial_ram().iter().copied().collect(),
        ..State::default()
    };
    let replay = support::replay::replay(
        rebuilt.layout(),
        rebuilt.bytecode(),
        rebuilt.bits(),
        &initial,
        rebuilt.final_pc(),
    )
    .unwrap();
    for (cycle, bits) in rebuilt.bits().iter().enumerate() {
        let pre = if cycle == 0 {
            &initial
        } else {
            &replay.cycles[cycle - 1]
        };
        let row = &rebuilt.bytecode().rows()[rebuilt.layout().bytecode_index(bits) as usize];
        let expected = support::replay::base_words(
            rebuilt.layout(),
            row,
            bits,
            &pre.registers,
            &pre.ram,
            replay.cycles[cycle].pc,
        );
        assert_eq!(
            rebuilt
                .cycle_words(cycle)
                .unwrap()
                .base_words(row.variant.unwrap().is_store(), rebuilt.layout().inc(bits)),
            expected
        );
    }
    assert_eq!(rebuilt.final_ram().len(), 32);
    for (index, &found) in rebuilt.final_ram().iter().enumerate() {
        assert_eq!(
            found,
            replay
                .final_state
                .ram
                .get(&(index as u64))
                .copied()
                .unwrap_or(0)
        );
    }
    assert_eq!(
        (
            facts[0].ram_word_index,
            facts[0].ram_pre_value,
            facts[0].ram_post_value
        ),
        (0, 0, 0)
    );
    assert_eq!(rebuilt.cycle_words(0).unwrap().ram_read_value, 0x3412);
    let read_bit = |point: [F128; 6]| {
        let lift = WordLift::new(&point).unwrap();
        base_word_with_lift(&rebuilt, &lift, BaseWord::RamReadValue).evaluate(&[F128::zero(); 6])
    };
    let (zero, one) = (F128::zero(), F128::one());
    assert_eq!(read_bit([zero; 6]), zero);
    assert_eq!(read_bit([zero, one, zero, zero, zero, zero]), zero);
    assert_eq!(read_bit([one, zero, zero, zero, zero, zero]), one);
}

#[test]
fn fact_differences_name_the_first_cycle_and_register_field() {
    let (_, _, witness) = support::counting_loop();
    for (cycle, field) in [
        (1, FactField::Rs1Value),
        (1, FactField::RdPreValue),
        (5, FactField::Rs2Value),
    ] {
        let mut facts = support::counting_loop_facts();
        let value = match field {
            FactField::Rs1Value => &mut facts[cycle].rs1_value,
            FactField::Rs2Value => &mut facts[cycle].rs2_value,
            FactField::RdPreValue => &mut facts[cycle].rd_pre_value,
            FactField::RamPreValue => unreachable!(),
        };
        let expected = *value;
        *value ^= 1;
        facts[63].bytecode_index = u32::MAX;
        assert_mismatch(rebuild(&witness, &facts), (cycle, field, expected));
    }
}

#[test]
fn absent_operands_and_nonaccess_ram_facts_do_not_replace_replayed_reads() {
    let (_, _, source) = support::counting_loop();
    let mut facts = support::counting_loop_facts();
    facts[0].rs1_value = u64::MAX;
    facts[0].rs2_value = u64::MAX;
    facts[0].ram_word_index = u64::MAX;
    facts[0].ram_pre_value = u64::MAX;
    facts[0].ram_post_value = u64::MAX;
    facts[63].rs1_value = u64::MAX;
    facts[63].rs2_value = u64::MAX;
    let witness = rebuild(&source, &facts).unwrap();
    let words = witness.cycle_words(0).unwrap();
    assert_eq!(words.rs1_value, 0);
    assert_eq!(words.rs2_value, 0);
    assert_eq!(words.ram_read_value, 0x3412);
    assert_eq!(witness.final_ram(), source.final_ram());
}

#[test]
fn load_facts_reject_ram_pre_values_and_register_reads_before_row_generation() {
    let (_, _, source) = support::counting_loop();
    let layout = source.layout();
    let program = [
        (RAM_START_ADDRESS, support::asm::auipc(2, 0)),
        (RAM_START_ADDRESS + 4, support::asm::addi(2, 2, -32)),
        (RAM_START_ADDRESS + 8, support::asm::ld(1, 2, 0)),
        (RAM_START_ADDRESS + 12, support::asm::jolt_success()),
    ];
    let bytecode = Arc::new(support::harness::bytecode(&program, layout));
    let mut initial = State::new(RAM_START_ADDRESS);
    initial.set_ram_word(0, 0x3412);
    let mut machine = support::harness::machine(&program, layout, &initial);
    let facts: Vec<_> = (0..4)
        .map(|_| {
            let record = machine.step().unwrap();
            support::harness::facts(&record, bytecode.index_of_pc(record.pc).unwrap())
        })
        .collect();
    for field in [FactField::RamPreValue, FactField::Rs2Value] {
        let mut changed = facts.clone();
        let expected = if field == FactField::RamPreValue {
            changed[2].ram_pre_value ^= 1;
            facts[2].ram_pre_value
        } else {
            changed[2].rs2_value ^= 1;
            changed[2].ram_word_index = u64::MAX;
            facts[2].rs2_value
        };
        let result = BinaryJoltWitness::from_facts(
            layout.clone(),
            StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
            &changed,
            vec![(0, 0x3412)],
        );
        assert_mismatch(result, (2, field, expected));
    }
}

#[test]
fn preprocessing_and_bit_replay_retain_the_supplied_arcs() {
    let (_, source, witness) = support::counting_loop();
    let bytecode = Arc::clone(witness.bytecode());
    let preprocessing = ProverPreprocessing::<TransparentBits>::new(
        Arc::clone(&bytecode),
        source.image(),
        MachineConfig::default(),
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap();
    assert!(Arc::ptr_eq(
        &bytecode,
        preprocessing.shared_bytecode().bytecode()
    ));
    let bits = Arc::clone(witness.bits());
    let replayed = BinaryJoltWitness::from_bits(
        witness.layout().clone(),
        StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
        Arc::clone(&bits),
        witness.initial_ram().to_vec(),
        witness.final_pc(),
    )
    .unwrap();
    assert!(Arc::ptr_eq(&bits, replayed.bits()));
    assert!(Arc::ptr_eq(&bytecode, replayed.bytecode()));
}

#[test]
fn constructors_return_a_typed_error_for_unallocatable_ram() {
    let memory = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: 0,
        program_size: Some(8),
    })
    .unwrap();
    let layout = Layout::new(1, 32, memory.get_lowest_address()).unwrap();
    let program = [
        (RAM_START_ADDRESS, support::asm::sd(1, 2, 0)),
        (RAM_START_ADDRESS + 4, support::asm::jal(0, 0)),
    ];
    let bytecode = Arc::new(support::harness::bytecode(&program, &layout));
    let bits: Arc<[BitsRow]> = (0..1).map(|_| [0; 4]).collect();
    assert!(matches!(
        BinaryJoltWitness::from_bits(
            layout.clone(),
            StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
            bits,
            vec![],
            RAM_START_ADDRESS
        ),
        Err(BinaryJoltProverError::RamAllocation { log_K_ram: 32, .. })
    ));
    let facts = [CycleFacts {
        next_pc: RAM_START_ADDRESS,
        ..CycleFacts::default()
    }];
    assert!(matches!(
        BinaryJoltWitness::from_facts(
            layout.clone(),
            StaticBytecode::new(Arc::clone(&bytecode)).unwrap(),
            &facts,
            vec![]
        ),
        Err(BinaryJoltProverError::RamAllocation { log_K_ram: 32, .. })
    ));
    assert!(matches!(
        BinaryJoltWitness::synthetic(
            1,
            layout,
            StaticBytecode::new(bytecode).unwrap(),
            &memory,
            vec![],
            1
        ),
        Err(BinaryJoltProverError::RamAllocation { log_K_ram: 32, .. })
    ));
}

#[test]
fn initial_state_reports_the_first_tuple_fault_across_validation_chunks() {
    let layout = Layout::new(1, 17, 0).unwrap();
    for threads in [1, 12] {
        let valid: Vec<_> = (0..=8192).map(|index| (index, 1)).collect();
        let ram = run_in_pool(threads, || {
            BinaryJoltWitness::initial_state(&layout, &valid)
        })
        .unwrap();
        assert!(ram[..8193].iter().all(|&word| word == 1));
        assert!(ram[8193..].iter().all(|&word| word == 0));
        for (first, expected) in [
            ((4095, 1), 4095),
            ((4094, 1), 4094),
            ((4096, 0), 4096),
            ((131_072, 1), 131_072),
        ] {
            let mut words: Vec<_> = (0..=8192).map(|index| (index, 1)).collect();
            words[4096] = first;
            words[8192] = (3, 0);
            let result = run_in_pool(threads, || {
                BinaryJoltWitness::initial_state(&layout, &words)
            });
            assert!(
                matches!(result, Err(BinaryJoltProverError::InitialRam { index }) if index == expected),
                "first tuple fault {first:?}, threads {threads}"
            );
        }
    }
}

#[test]
fn initial_state_populates_literal_sparse_words_and_zero_gaps() {
    let layout = Layout::new(1, 17, 0).unwrap();
    let mut initial = vec![
        (0, 0x0123_4567_89ab_cdef),
        (1, 0xfedc_ba98_7654_3210),
        (4095, 0x8877_6655_4433_2211),
        (4096, 0x1020_3040_5060_7080),
        (65535, 0x55aa_55aa_55aa_55aa),
        (65536, 0xaa55_aa55_aa55_aa55),
        (131_071, 0x8000_0000_0000_0001),
    ];
    initial.extend((8192..16384).map(|index| (index, 1)));
    initial.sort_unstable_by_key(|&(index, _)| index);
    for threads in [1, 12] {
        let ram = run_in_pool(threads, || {
            BinaryJoltWitness::initial_state(&layout, &initial)
        })
        .unwrap();
        assert_eq!(ram.len(), 131_072);
        for (index, &word) in ram.iter().enumerate() {
            let expected = match index {
                0 => 0x0123_4567_89ab_cdef,
                1 => 0xfedc_ba98_7654_3210,
                4095 => 0x8877_6655_4433_2211,
                4096 => 0x1020_3040_5060_7080,
                8192..=16383 => 1,
                65535 => 0x55aa_55aa_55aa_55aa,
                65536 => 0xaa55_aa55_aa55_aa55,
                131_071 => 0x8000_0000_0000_0001,
                _ => 0,
            };
            assert_eq!(word, expected, "RAM word {index}, threads {threads}");
        }
    }
}

// keep: (c) a synthetic witness's reads follow the state its own rows replay
#[test]
fn synthetic_witness_reads_follow_the_replayed_pre_state() {
    let witness = synthetic();
    let initial = State {
        ram: witness.initial_ram().iter().copied().collect(),
        ..State::default()
    };
    let (mut registers, mut ram) = (initial.registers, initial.ram);
    for (cycle, bits) in witness.bits().iter().enumerate() {
        let layout = witness.layout();
        let words = witness.cycle_words(cycle).unwrap();
        let row = &witness.bytecode().rows()[layout.bytecode_index(bits) as usize];
        let next_pc = match witness.bits().get(cycle + 1) {
            Some(next) => witness.bytecode().rows()[layout.bytecode_index(next) as usize].pc,
            None => witness.final_pc(),
        };
        let base = support::replay::base_words(layout, row, bits, &registers, &ram, next_pc);
        let store = row.variant.unwrap().is_store();
        assert_eq!(words.base_words(store, layout.inc(bits)), base);
        if store {
            *ram.entry(layout.ram_index(bits)).or_default() =
                base.ram_read_value ^ layout.inc(bits);
        } else {
            registers[usize::from(row.rd)] = base.rd_write_value;
        }
    }
}

// keep: (e) raw bits with a wrong row count, initial RAM, fetched row or chunk
// indicator are rejected by name
#[test]
fn raw_bits_reject_noncanonical_rows_and_initial_ram() {
    let witness = synthetic();
    let layout = witness.layout();
    let build = |bits: Vec<BitsRow>, initial_ram| {
        BinaryJoltWitness::from_bits(
            layout.clone(),
            StaticBytecode::new(Arc::clone(witness.bytecode())).unwrap(),
            bits.into(),
            initial_ram,
            witness.final_pc(),
        )
    };
    assert!(matches!(
        build(vec![[0; 4]; 3], vec![]),
        Err(BinaryJoltProverError::RowCount {
            expected: 4,
            bits: 3,
            words: 0
        })
    ));
    for memory in [
        vec![(0, 0)],
        vec![(1, 1), (0, 2)],
        vec![(0, 1), (0, 2)],
        vec![(1_u64 << layout.log_K_ram(), 1)],
    ] {
        assert!(matches!(
            build(witness.bits().to_vec(), memory),
            Err(BinaryJoltProverError::InitialRam { .. })
        ));
    }
    let mut invalid = witness.bits().to_vec();
    layout.write_bytecode_index(&mut invalid[0], 7).unwrap();
    assert!(matches!(
        build(invalid, witness.initial_ram().to_vec()),
        Err(BinaryJoltProverError::InvalidBytecode { cycle: 0, index: 7 })
    ));
    let mut malformed = witness.bits().to_vec();
    let start = usize::from(layout.pos_ra()[0].start());
    for column in [start, start + 1] {
        malformed[0][column / 64] |= 1_u64 << (column % 64);
    }
    assert!(matches!(
        build(malformed, witness.initial_ram().to_vec()),
        Err(BinaryJoltProverError::MultipleIndicators { .. })
    ));
}
