mod chunks;
mod emission;

use emission::{emission_fixture, EmittedRows};
#[cfg(feature = "test-utils")]
mod source_tests {
    include!("source_tests.rs");
}

use super::{FactTable, ReplayContext, ReplayDestination, ReplayRow, ReplayState};
use crate::error::{BinaryJoltProverError, FactField};
use crate::key::StaticBytecode;
use crate::plane::{BinaryJoltWitness, CycleReader, CycleWords, IncrementalReplay, WitnessTrace};
use binary_jolt_arith::TraceExponentError;
use binary_jolt_arith::{
    BitsRow, Bytecode, Configuration, CycleError, CycleFacts, Layout, Variant, WitnessError,
};
use binary_jolt_isa::{decode_instruction, Profile};
use binary_jolt_kernels::memory::ports::RamPortEvents;
use binary_jolt_kernels::par::CycleChunks;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::HostTraceColumns;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use rayon::ThreadPoolBuilder;
use std::sync::Arc;

// keep: (a) incremental replay rejects oversized traces before allocating columns
#[test]
fn incremental_replay_refuses_an_oversized_trace() {
    let (layout, bytecode, _) = emission_fixture();
    let bytecode = StaticBytecode::new(bytecode).unwrap();
    assert!(matches!(
        IncrementalReplay::new(layout, bytecode, Vec::new(), 32),
        Err(BinaryJoltProverError::Verifier(
            BinaryJoltVerifierError::TraceExponentTooLarge(TraceExponentError { log_t: 32 })
        ))
    ));
}

// keep: (b) a partial final sheet group counts as a whole cycle before RAM is prepared
#[cfg(target_pointer_width = "64")]
#[test]
fn replay_counts_a_partial_final_sheet_group() {
    let two_sheets_at_cap = 1_usize << 32;
    BinaryJoltWitness::check_trace_rows(two_sheets_at_cap, 1).unwrap();
    assert!(matches!(
        BinaryJoltWitness::check_trace_rows(two_sheets_at_cap + 1, 1),
        Err(BinaryJoltProverError::Verifier(
            BinaryJoltVerifierError::TraceExponentTooLarge(TraceExponentError { log_t: 32 })
        ))
    ));
}

#[test]
fn replay_retains_every_register_in_the_configured_domain() {
    for configuration in Configuration::ALL {
        let count = configuration.register_count();
        let mut registers = ReplayState::new(0, 0).registers;
        for address in 0..count {
            assert_eq!(registers.get(address), Some(&0));
            *registers.get_mut(address).unwrap() = 0x1234_5678 ^ address as u64;
        }
        let retained = registers;
        for address in 0..count {
            assert_eq!(retained.get(address), Some(&(0x1234_5678 ^ address as u64)));
        }
        assert_eq!(registers.iter_mut().count(), count);
        for address in count..=64 {
            assert!(registers.get(address).is_none());
            assert!(registers.get_mut(address).is_none());
        }
    }
}

#[test]
fn replay_emits_immutable_rows_with_successor_and_segment_boundary_pcs() {
    let (layout, bytecode, facts) = emission_fixture();
    let trace_layout = TraceLayout::new(&layout);
    let fields = trace_layout.fields().packed::<u64>().unwrap();
    let table = FactTable::new(&layout, &bytecode, fields).unwrap();
    let context = ReplayContext::new(&layout, &bytecode, fields, &RamPortEvents::EMPTY, None);
    for (cycles, next_pc) in [(1, 4), (3, 12), (4, 99)] {
        let mut output = EmittedRows {
            cycles,
            capacity: cycles,
            rows: Vec::new(),
        };
        context
            .run_facts_with_table::<1, _>(
                &table,
                0,
                &facts[..cycles],
                &mut output,
                &mut ReplayState::new(next_pc, 0),
                &mut [0_u64][..],
            )
            .unwrap();
        let expected = [
            [0, 0, 0, 0, 4, 0],
            [0, 0, 0, 0, 8, 0],
            [0, 0, 0, 0, 12, 0],
            [0, 0, 0, 0, 99, 0],
        ];
        assert_eq!(
            output
                .rows()
                .iter()
                .map(|row| row.words)
                .collect::<Vec<_>>(),
            expected[..cycles]
        );
        assert_eq!(
            output
                .rows()
                .iter()
                .map(|row| row.bits[0])
                .collect::<Vec<_>>(),
            [
                [0, 0, 0, 0],
                [0, 1 << 48, 0, 0],
                [0, 1 << 49, 0, 0],
                [0, 1 << 50, 0, 0],
            ][..cycles]
        );
        for (index, row) in output.rows().iter().enumerate() {
            let fields = context.fields.fields();
            assert_eq!(
                context.fields.read(fields.bytecode_index(), row.digits),
                index as u64
            );
            assert_eq!(
                context.fields.read(fields.variant(), row.digits),
                Variant::JAL_X0.index() as u64
            );
        }
    }
}

#[test]
fn replay_destination_failure_stops_before_later_semantic_fault() {
    let (layout, bytecode, mut facts) = emission_fixture();
    facts[3].bytecode_index = u32::MAX;
    let trace_layout = TraceLayout::new(&layout);
    let mut output = EmittedRows {
        cycles: facts.len(),
        capacity: 1,
        rows: Vec::new(),
    };
    let fields = trace_layout.fields().packed::<u64>().unwrap();
    let table = FactTable::new(&layout, &bytecode, fields).unwrap();
    let result = ReplayContext::new(&layout, &bytecode, fields, &RamPortEvents::EMPTY, None)
        .run_facts_with_table::<1, _>(
            &table,
            0,
            &facts,
            &mut output,
            &mut ReplayState::new(99, 0),
            &mut [0_u64][..],
        );
    assert!(matches!(
        result,
        Err(BinaryJoltProverError::CycleIndex { cycle: 1, rows: 1 })
    ));
    assert_eq!(output.rows().len(), 1);
    assert_eq!(output.rows()[0].words, [0, 0, 0, 0, 4, 0]);
    assert_eq!(output.rows()[0].bits, [[0; 4]]);
}

// keep: (c) a repeated suffix starts after the last change in a digit or a replay word
#[test]
fn replay_finds_constant_suffix_across_chunks_and_checks_final_successor() {
    let (layout, bytecode, _) = emission_fixture();
    let bytecode = StaticBytecode::new(Arc::new(bytecode)).unwrap();
    let geometry = CycleChunks::new(13, 0).unwrap();
    let boundary = geometry.chunk_len();
    let mut facts = vec![
        CycleFacts {
            bytecode_index: 1,
            next_pc: 4,
            ..CycleFacts::default()
        };
        geometry.len()
    ];
    facts[boundary - 1].bytecode_index = 0;

    for threads in [1, 2] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for (next_pc, expected) in [(4, boundary), (8, geometry.len() - 1)] {
            facts.last_mut().unwrap().next_pc = next_pc;
            let witness = pool
                .install(|| {
                    BinaryJoltWitness::from_facts(
                        layout.clone(),
                        bytecode.clone(),
                        &facts,
                        Vec::new(),
                    )
                })
                .unwrap();
            let WitnessTrace::Narrow(narrow) = &witness.trace else {
                panic!("fixture uses narrow packed digits");
            };
            let reader = CycleReader::new(witness.view(), &narrow.trace);
            assert_eq!(reader.constant_tail(), Some(expected));
            assert_eq!(narrow.trace.constant_tail(), None);
            assert_eq!(reader.bytecode_index(boundary - 1), Some(0));
            assert_eq!(reader.bytecode_index(boundary), Some(1));
            assert_eq!(reader.bytecode_index(geometry.len()), None);
        }
    }
}

mod fact_sheet_tests {
    include!("fact_sheet_tests.rs");
}
