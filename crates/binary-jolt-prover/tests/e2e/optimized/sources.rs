//! Committed-table ground truth for the replay cache and packed kernel source.
use crate::support;

use binary_jolt_arith::{BitsRow, LaneWitness, Layout};
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_kernels::{
    reduction::g_pass_digits,
    source::layout::TraceLayout,
    source::{CycleSource, PreparationShape, ValidatedTrace},
};
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::state::BinaryProofState;
use common::constants::RAM_START_ADDRESS;
use jolt_field::{Zero, F128};
use jolt_kernels::{KernelError, LifecycleViolation};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::Arc;
use support::{narrow, PROGRAMS};

/// The narrow witness's checked trace view, the state's source.
fn narrow_source(witness: &BinaryJoltWitness) -> Arc<TraceView<u64>> {
    Arc::clone(narrow(witness).view())
}

fn witnesses() -> impl Iterator<Item = BinaryJoltWitness> {
    let programs = PROGRAMS
        .into_iter()
        .map(|program| support::program_fixture(program, 6).2);
    let instructions = [
        support::asm::sd(1, 2, 0),
        support::asm::sll(3, 4, 5),
        support::asm::slt(6, 7, 8),
        support::asm::bne(9, 10, 4),
    ];
    let seeded = [(4, 5), (10, 14), (20, 20)]
        .into_iter()
        .flat_map(move |widths| {
            [(0x6469_6769_7473, 4), (123, 2)]
                .into_iter()
                .map(move |(seed, len)| synthetic(seed, widths, &instructions[..len]))
        });
    programs
        .chain(seeded)
        .chain(std::iter::once_with(|| support::separating_fixture().2))
}

/// A synthetic witness over `instructions` at bytecode and RAM widths `(b, a)`.
fn synthetic(seed: u64, (b, a): (usize, usize), instructions: &[u32]) -> BinaryJoltWitness {
    let (statement, _, small) = support::counting_loop();
    let layout = Layout::new(b, a, small.layout().lowest_address()).unwrap();
    let program: Vec<_> = (RAM_START_ADDRESS..)
        .step_by(4)
        .zip(instructions.iter().copied())
        .collect();
    let bytecode = Arc::new(support::harness::bytecode(&program, &layout));
    BinaryJoltWitness::synthetic(
        seed,
        layout,
        StaticBytecode::new(bytecode).unwrap(),
        &statement.device.memory_layout,
        small.initial_ram().to_vec(),
        6,
    )
    .unwrap()
}

fn bit(row: &BitsRow, column: usize) -> bool {
    row[column / 64] >> (column % 64) & 1 != 0
}

// keep: (c) column accessors are total and match the chunk order
#[test]
fn source_column_accessors_match_the_literal_numbering() {
    for (b, a) in [(4, 5), (10, 14), (20, 20), (3, 32)] {
        let layout = Layout::new(b, a, 0).unwrap();
        let columns = TraceLayout::new(&layout);
        let d_b = layout.bytecode_ra().len();
        let d_a = layout.ram_ra().len();
        let d = d_b + d_a;
        assert_eq!(columns.bytecode_chunks(), (0..d_b).collect::<Vec<_>>());
        assert_eq!(columns.ram_chunks(), (d_b..d).collect::<Vec<_>>());
        for chunk in 0..d_b {
            assert_eq!(columns.bytecode_chunk(chunk), Some(chunk));
        }
        for chunk in 0..d_a {
            assert_eq!(columns.ram_chunk(chunk), Some(d_b + chunk));
        }
        for absent in [d_b, usize::MAX] {
            assert_eq!(columns.bytecode_chunk(absent), None);
        }
        for absent in [d_a, usize::MAX] {
            assert_eq!(columns.ram_chunk(absent), None);
        }
        assert_eq!(columns.pos_digits(), 2);
        assert_eq!(columns.pos(0), Some(d));
        assert_eq!(columns.pos(1), Some(d + 1));
        assert_eq!(columns.pos(2), None);
        assert_eq!(columns.pos(usize::MAX), None);
    }
}

fn check_decoded(witness: &BinaryJoltWitness) {
    let layout = witness.layout();
    let trace = narrow(witness);
    let cycles = trace.reader();
    let slice = trace.view().as_slice();
    let packed = slice.fields();
    let fields = packed.fields();
    let mut counts = [0_u64; 64];
    assert_eq!(slice.cycles(), witness.bits().len());
    for (cycle, (&digits, committed)) in
        slice.digits().iter().zip(witness.bits().iter()).enumerate()
    {
        let read = |field| packed.read(field, digits);
        assert_eq!(
            slice.word(TraceLayout::inc_word(), cycle),
            Some(layout.inc(committed))
        );
        assert_eq!(
            read(fields.bytecode_index()),
            layout.bytecode_index(committed)
        );
        assert_eq!(read(fields.ram_index()), layout.ram_index(committed));
        for (chunk, &field) in layout
            .bytecode_ra()
            .iter()
            .zip(fields.bytecode_fields())
            .chain(layout.ram_ra().iter().zip(fields.ram_fields()))
            .chain(layout.pos_ra().iter().zip(fields.pos_fields().iter()))
        {
            assert_eq!(field.bits(), usize::from(chunk.bits()));
            assert_eq!(
                read(field),
                u64::from(chunk.full(committed).trailing_zeros())
            );
        }
        let pos = layout.pos(committed);
        let [low, high] = fields.pos_fields();
        assert_eq!(
            read(low),
            u64::from(pos) & layout.pos_ra()[0].indicators() as u64
        );
        assert_eq!(read(high), u64::from(pos) >> layout.pos_ra()[0].bits());
        for (field, column) in [
            (fields.keys_differ(), layout.keys_differ()),
            (fields.should_branch(), layout.should_branch()),
            (fields.jalr_low_bit(), layout.jalr_low_bit()),
        ] {
            assert_eq!(read(field), u64::from(bit(committed, column)));
        }
        let row = &witness.bytecode().rows()[layout.bytecode_index(committed) as usize];
        let variant = row.variant.unwrap();
        let selector = layout.configuration().selector(variant).unwrap();
        assert_eq!(read(fields.variant()), selector as u64);
        counts[selector] += 1;
        let expected = LaneWitness::compute(
            layout,
            row,
            &witness
                .cycle_words(cycle)
                .unwrap()
                .base_words(variant.is_store(), layout.inc(committed)),
            committed,
        );
        let found = cycles.lane(cycle).unwrap();
        for column in 0..LaneWitness::COLUMNS {
            assert_eq!(
                found.bit(column),
                expected.bit(column),
                "cycle {cycle}, column {column}"
            );
        }
    }
    assert_eq!(*witness.variant_cycles(), counts);
}

/// `from_bits` on the committed rows rebuilds the trace tables of `witness`.
fn check_rebuilt(witness: &BinaryJoltWitness) {
    let from_bits = BinaryJoltWitness::from_bits(
        witness.layout().clone(),
        StaticBytecode::new(Arc::clone(witness.bytecode())).unwrap(),
        Arc::clone(witness.bits()),
        witness.initial_ram().to_vec(),
        witness.final_pc(),
    )
    .unwrap();
    for candidate in [witness, &from_bits] {
        check_decoded(candidate);
        check_source(candidate);
    }
    let [replayed, rebuilt] =
        [witness, &from_bits].map(|witness| narrow(witness).view().as_slice());
    assert_eq!(replayed.digits(), rebuilt.digits());
    for cycle in 0..replayed.cycles() {
        for word in 0..TraceLayout::TRACE_WORDS {
            assert_eq!(replayed.word(word, cycle), rebuilt.word(word, cycle));
        }
    }
    assert_eq!(witness.variant_cycles(), from_bits.variant_cycles());
}

fn check_source(witness: &BinaryJoltWitness) {
    let source = narrow_source(witness);
    let columns = source.layout();
    let layout = witness.layout();
    assert_eq!(source.cycles(), witness.bits().len());
    assert_eq!(source.bytecode_rows(), witness.bytecode().rows().len());
    for column in 0..source.digit_columns() {
        assert_eq!(
            source.by_row(column),
            [
                columns.variant(),
                columns.rs1(),
                columns.rs2(),
                columns.rd()
            ]
            .contains(&column)
        );
    }
    for (cycle, committed) in witness.bits().iter().enumerate() {
        let index = layout.bytecode_index(committed) as usize;
        let row = &witness.bytecode().rows()[index];
        let variant = row.variant.unwrap();
        let selector = layout.configuration().selector(variant);
        let words = witness.cycle_words(cycle).unwrap();
        assert_eq!(source.bytecode_index(cycle), index);
        assert_eq!(source.row_digit(columns.variant(), index), selector);
        for (column, expected) in [
            (columns.rs1(), row.rs1),
            (columns.rs2(), row.rs2),
            (columns.rd(), row.rd),
        ] {
            assert_eq!(source.bits(column), 5);
            assert_eq!(source.digit(column, cycle), Some(usize::from(expected)));
            assert_eq!(source.row_digit(column, index), Some(usize::from(expected)));
        }
        assert_eq!(source.bits(columns.store()), 0);
        assert_eq!(
            source.digit(columns.store(), cycle),
            variant.is_store().then_some(0)
        );
        for (word, expected) in [
            (TraceLayout::rs1_value(), words.rs1_value),
            (TraceLayout::rs2_value(), words.rs2_value),
            (TraceLayout::rd_pre_value(), words.rd_pre_value),
            (TraceLayout::ram_read_value(), words.ram_read_value),
            (TraceLayout::next_pc(), words.next_pc),
            (TraceLayout::inc_word(), layout.inc(committed)),
        ] {
            assert_eq!(source.trace_word(word, cycle), expected);
        }
        for (column, width, expected) in [
            (columns.variant(), 6, selector),
            (
                columns.shift_kind(),
                3,
                variant.shift().map(|shift| shift.kind.index()),
            ),
            (
                columns.access_kind(),
                4,
                variant
                    .access()
                    .and_then(|access| access.kind)
                    .map(|kind| kind.index()),
            ),
            (
                columns.key_kind(),
                3,
                variant.key_kind().map(|kind| kind.index()),
            ),
            (columns.branch(), 0, variant.branch().map(|_| 0)),
            (
                columns.keys_differ(),
                0,
                bit(committed, layout.keys_differ()).then_some(0),
            ),
            (
                columns.should_branch(),
                0,
                bit(committed, layout.should_branch()).then_some(0),
            ),
            (
                columns.jalr_low_bit(),
                0,
                bit(committed, layout.jalr_low_bit()).then_some(0),
            ),
        ] {
            assert_eq!(source.bits(column), width);
            assert_eq!(source.digit(column, cycle), expected);
        }
        for (chunk, column) in layout
            .bytecode_ra()
            .iter()
            .zip(columns.bytecode_chunks())
            .chain(layout.ram_ra().iter().zip(columns.ram_chunks()))
        {
            assert_eq!(source.bits(*column), usize::from(chunk.bits()));
            assert_eq!(
                source.digit(*column, cycle),
                Some(chunk.full(committed).trailing_zeros() as usize)
            );
        }
        for (digit, chunk) in layout.pos_ra().into_iter().enumerate() {
            let column = columns.pos(digit).unwrap();
            assert_eq!(source.bits(column), usize::from(chunk.bits()));
            assert_eq!(
                source.digit(column, cycle),
                Some(chunk.full(committed).trailing_zeros() as usize)
            );
        }
        for column in 0..layout.used_columns() {
            let expected = if column < u64::BITS as usize {
                assert_eq!(columns.committed(column), None);
                source.trace_word(TraceLayout::inc_word(), cycle) >> column & 1 != 0
            } else {
                let (digit, value) = columns.committed(column).unwrap();
                source.digit(digit, cycle) == Some(value)
            };
            assert_eq!(
                bit(committed, column),
                expected,
                "cycle {cycle}, column {column}"
            );
        }
    }
    for (index, row) in witness.bytecode().rows().iter().enumerate() {
        for (word, expected) in [
            (TraceLayout::imm(), row.imm),
            (TraceLayout::fall_through_pc(), row.fall_through_pc),
            (TraceLayout::pc_plus_imm(), row.pc_plus_imm),
            (TraceLayout::pc(), row.pc),
        ] {
            assert_eq!(source.bytecode_word(word, index), expected);
        }
        assert_eq!(
            source.row_digit(columns.variant(), index),
            row.variant
                .and_then(|variant| layout.configuration().selector(variant))
        );
    }
    for column in layout.used_columns()..256 {
        assert_eq!(columns.committed(column), None);
    }
    let mut rng = StdRng::seed_from_u64(0x7765_6967_6874);
    let mut weights = vec![F128::zero(); 256];
    for weight in &mut weights[..layout.used_columns()] {
        *weight = F128::from_raw(rng.gen());
    }
    let mut session = BinaryProofState::for_witness(narrow(witness)).unwrap();
    let trace = session.prepare_source().unwrap();
    check_groups(&mut session, &source);
    let tables =
        g_pass_digits(&trace, columns.column_map(), std::slice::from_ref(&weights)).unwrap();
    for (cycle, committed) in witness.bits().iter().enumerate() {
        let expected = weights
            .iter()
            .enumerate()
            .filter(|(column, _)| bit(committed, *column))
            .fold(F128::zero(), |sum, (_, weight)| sum + *weight);
        assert_eq!(tables[0][cycle], expected);
    }
}

/// Every byte of the seven groups is the digit of its column and cycle, plus
/// one in an optional group, where zero marks an absent digit.
fn check_groups(session: &mut BinaryProofState, source: &TraceView<u64>) {
    let columns = source.layout();
    let pos = [columns.pos(0).unwrap(), columns.pos(1).unwrap()];
    let selectors = [
        columns.variant(),
        pos[0],
        pos[1],
        columns.shift_kind(),
        columns.access_kind(),
        columns.key_kind(),
        columns.branch(),
        columns.should_branch(),
    ];
    let shared = session.source_mut();
    let present = [
        (
            shared.take_bytecode_group().unwrap(),
            columns.bytecode_chunks(),
        ),
        (shared.take_ram_group().unwrap(), columns.ram_chunks()),
        (shared.take_pos_group().unwrap(), &pos[..]),
        (
            shared.take_register_group().unwrap(),
            &[columns.rs1(), columns.rs2(), columns.rd()][..],
        ),
    ];
    let optional = [
        (shared.take_selector_group().unwrap(), &selectors[..]),
        (shared.take_store_group().unwrap(), &[columns.store()][..]),
        (
            shared.take_flag_group().unwrap(),
            &[columns.keys_differ()][..],
        ),
    ];
    let bytes = present
        .iter()
        .map(|(group, _)| group.bytes().len())
        .sum::<usize>()
        + optional
            .iter()
            .map(|(group, _)| group.bytes().len())
            .sum::<usize>();
    let chunks = columns.bytecode_chunks().len() + columns.ram_chunks().len();
    assert_eq!(bytes / source.cycles(), chunks + 5 + selectors.len() + 2);
    let layout = columns.layout();
    if (layout.log_K_bytecode(), layout.log_K_ram()) == (20, 20) {
        assert_eq!(bytes / source.cycles(), 25);
    }
    let check = |bytes: &[u8], found: (&[usize], usize), expected: &[usize], absent: bool| {
        assert_eq!(found, (expected, source.cycles()));
        assert_eq!(bytes.len(), source.cycles() * expected.len());
        for (cycle, bytes) in bytes.chunks_exact(expected.len()).enumerate() {
            for (&column, &found) in expected.iter().zip(bytes) {
                let digit = source.digit(column, cycle);
                let encoded = if absent {
                    digit.map_or(0, |digit| digit + 1)
                } else {
                    digit.unwrap()
                };
                assert_eq!(
                    usize::from(found),
                    encoded,
                    "cycle {cycle}, column {column}"
                );
            }
        }
    };
    for (group, expected) in &present {
        check(
            group.bytes(),
            (group.columns(), group.cycles()),
            expected,
            false,
        );
    }
    for (group, expected) in &optional {
        check(
            group.bytes(),
            (group.columns(), group.cycles()),
            expected,
            true,
        );
    }
    for (name, take) in TAKES {
        assert_violation(take(session), name, LifecycleViolation::AlreadyTaken);
    }
}

// keep: (c) the packed source equals the committed rows, fetched rows and lane relation
#[test]
fn source_matches_committed_rows_words_groups_and_weighted_sum() {
    let columns = TraceLayout::new(&Layout::new(17, 32, 0).unwrap());
    let variant = columns.fields().variant();
    assert_eq!((variant.shift(), variant.bits()), (58, 6));
    for witness in witnesses() {
        check_rebuilt(&witness);
    }
}

// keep: (c) the bulk decoder agrees with the scalar digits at every range and prefix width
#[test]
fn bulk_digits_match_scalar_encoding_and_zero_wrong_lengths() {
    for witness in witnesses() {
        let source = narrow_source(&witness);
        let columns = source.digit_columns();
        let mut committed_rows = Vec::new();
        for committed in witness.bits().iter() {
            let layout = witness.layout();
            let row = &witness.bytecode().rows()[layout.bytecode_index(committed) as usize];
            let variant = row.variant.unwrap();
            let selector = layout.configuration().selector(variant).unwrap();
            let mut digits: Vec<_> = layout
                .bytecode_ra()
                .iter()
                .chain(layout.ram_ra())
                .chain(layout.pos_ra().iter())
                .map(|chunk| chunk.full(committed).trailing_zeros() as u16 + 1)
                .collect();
            digits.extend([
                selector as u16 + 1,
                variant
                    .shift()
                    .map_or(0, |shift| shift.kind.index() as u16 + 1),
                variant
                    .access()
                    .and_then(|access| access.kind)
                    .map_or(0, |kind| kind.index() as u16 + 1),
                variant.key_kind().map_or(0, |kind| kind.index() as u16 + 1),
                u16::from(variant.branch().is_some()),
                u16::from(bit(committed, layout.keys_differ())),
                u16::from(bit(committed, layout.should_branch())),
                u16::from(bit(committed, layout.jalr_low_bit())),
                u16::from(row.rs1) + 1,
                u16::from(row.rs2) + 1,
                u16::from(row.rd) + 1,
                u16::from(variant.is_store()),
            ]);
            assert_eq!(digits.len(), source.digit_columns());
            committed_rows.push(digits);
        }
        let absent = vec![0; columns];
        for cycles in [
            0..source.cycles(),
            3..17,
            11..61,
            source.cycles() - 2..source.cycles() + 2,
        ] {
            let expected: Vec<_> = cycles
                .clone()
                .map(|cycle| {
                    let row = committed_rows.get(cycle).unwrap_or(&absent);
                    for (column, &digit) in row.iter().enumerate() {
                        let scalar = source
                            .digit(column, cycle)
                            .map_or(0, |digit| u16::try_from(digit + 1).unwrap());
                        assert_eq!(digit, scalar, "cycle {cycle}, column {column}");
                    }
                    row.as_slice()
                })
                .collect();
            for count in 1..=columns {
                let mut output = vec![u16::MAX; cycles.len() * count];
                source.digits_prefix(cycles.clone(), count, &mut output);
                for (found, expected) in output.chunks_exact(count).zip(&expected) {
                    assert_eq!(found, &expected[..count]);
                }
            }
            let mut output = vec![u16::MAX; cycles.len() * columns];
            source.digits(cycles.clone(), &mut output);
            assert_eq!(output, expected.concat());
            for wrong_len in [output.len() - 1, output.len() + 1] {
                let mut output = vec![u16::MAX; wrong_len];
                source.digits(cycles.clone(), &mut output);
                assert!(output.iter().all(|&slot| slot == 0));
            }
        }
        let mut output = [u16::MAX; 7];
        source.digits(0..usize::MAX, &mut output);
        assert_eq!(output, [0; 7]);
        for (cycles, count) in [
            (0..source.cycles(), columns + 1),
            (0..source.cycles(), source.layout().rs1()),
            (0..usize::MAX, columns),
            (0..source.cycles(), 0),
        ] {
            let mut output = [u16::MAX; 7];
            source.digits_prefix(cycles, count, &mut output);
            assert_eq!(output, [0; 7]);
        }
        source.digits_prefix(0..source.cycles(), 0, &mut []);
    }
}

fn assert_violation<T>(
    result: Result<T, KernelError<F128>>,
    resource: &str,
    violation: LifecycleViolation,
) {
    let Err(KernelError::Lifecycle {
        resource: found,
        violation: actual,
    }) = result
    else {
        panic!("expected a lifecycle error for {resource}");
    };
    assert_eq!((found, actual), (resource, violation));
}

type Take = fn(&mut BinaryProofState) -> Result<(), KernelError<F128>>;
const TAKES: [(&str, Take); 7] = [
    ("bytecode chunk group", |state| {
        state.source_mut().take_bytecode_group().map(drop)
    }),
    ("RAM chunk group", |state| {
        state.source_mut().take_ram_group().map(drop)
    }),
    ("selector group", |state| {
        state.source_mut().take_selector_group().map(drop)
    }),
    ("Pos group", |state| {
        state.source_mut().take_pos_group().map(drop)
    }),
    ("register group", |state| {
        state.source_mut().take_register_group().map(drop)
    }),
    ("store group", |state| {
        state.source_mut().take_store_group().map(drop)
    }),
    ("flag group", |state| {
        state.source_mut().take_flag_group().map(drop)
    }),
];

// keep: (a) each source group is taken once and the plan and trace are released with their last handle
#[test]
fn shared_source_enforces_group_ownership_and_shared_lifetimes() {
    let (_, _, witness) = support::counting_loop();
    let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    for (_, take) in TAKES {
        assert_violation(take(&mut session), "source", LifecycleViolation::Unwritten);
    }
    assert_violation(
        session.source_mut().plan().map(drop),
        "source",
        LifecycleViolation::Unwritten,
    );
    let trace = session.prepare_source().unwrap();
    let warm = session.prepare_source().unwrap();
    assert!(Arc::ptr_eq(&trace, &warm));
    assert!(Arc::ptr_eq(&trace, &session.prepare_source().unwrap()));
    for (_, take) in TAKES {
        take(&mut session).unwrap();
        assert!(Arc::ptr_eq(&trace, &session.prepare_source().unwrap()));
    }
    for (group, take) in TAKES {
        assert_violation(take(&mut session), group, LifecycleViolation::AlreadyTaken);
    }
    assert_violation(
        session.source_mut().release_plan(),
        "scatter plan",
        LifecycleViolation::Unwritten,
    );
    let plan = session.source_mut().plan().unwrap();
    let plan_again = session.source_mut().plan().unwrap();
    assert!(Arc::ptr_eq(&plan, &plan_again));
    let weak_plan = Arc::downgrade(&plan);
    session.source_mut().release_plan().unwrap();
    session.source_mut().release_plan().unwrap();
    assert_violation(
        session.source_mut().plan().map(drop),
        "scatter plan",
        LifecycleViolation::AlreadyTaken,
    );
    assert!(weak_plan.upgrade().is_some());
    drop(plan);
    drop(plan_again);
    assert!(weak_plan.upgrade().is_none());
    assert!(Arc::ptr_eq(&trace, &session.prepare_source().unwrap()));
    for (group, take) in TAKES {
        assert_violation(take(&mut session), group, LifecycleViolation::AlreadyTaken);
    }
    let weak_trace = Arc::downgrade(&trace);
    let weak_source = Arc::downgrade(trace.source());
    drop(trace);
    drop(warm);
    assert!(weak_trace.upgrade().is_some());
    assert!(weak_source.upgrade().is_some());
    drop(session);
    assert!(weak_trace.upgrade().is_none());
    assert!(weak_source
        .upgrade()
        .is_some_and(|source| Arc::ptr_eq(&source, &narrow_source(&witness))));

    let mut tail_session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    let trace = tail_session.prepare_source().unwrap();
    let router = tail_session.prepare_source().unwrap();
    assert!(Arc::ptr_eq(&trace, &router));
    let _selectors = tail_session.source_mut().take_selector_group().unwrap();
    let warm = tail_session.prepare_source().unwrap();
    assert!(Arc::ptr_eq(&trace, &warm));
    let _bytecode = tail_session.source_mut().take_bytecode_group().unwrap();
    let _ram = tail_session.source_mut().take_ram_group().unwrap();
    assert_violation(
        tail_session.source_mut().take_selector_group(),
        "selector group",
        LifecycleViolation::AlreadyTaken,
    );
}

// keep: (c) the digit columns keep their literal numbering and the (20, 20) request its memory walk
#[test]
fn digit_columns_keep_their_numbering_and_preparation_shape() {
    for witness in witnesses() {
        let layout = witness.layout();
        let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
        let trace = session.prepare_source().unwrap();
        let source = trace.source();
        let columns = source.layout();
        let d = columns.bytecode_chunks().len() + columns.ram_chunks().len();
        assert_eq!(
            (0..source.digit_columns())
                .filter(|&column| source.by_row(column))
                .collect::<Vec<_>>(),
            [d + 2, d + 10, d + 11, d + 12]
        );
        assert_eq!(
            [
                columns.pos(0).unwrap(),
                columns.pos(1).unwrap(),
                columns.variant(),
                columns.shift_kind(),
                columns.access_kind(),
                columns.key_kind(),
                columns.branch(),
                columns.keys_differ(),
                columns.should_branch(),
                columns.jalr_low_bit(),
                columns.rs1(),
                columns.rs2(),
                columns.rd(),
                columns.store(),
            ],
            std::array::from_fn::<_, 14, _>(|i| d + i)
        );
        assert_eq!(
            trace.preparation_shape(),
            if (layout.log_K_bytecode(), layout.log_K_ram()) == (20, 20) {
                PreparationShape::WitnessMemory
            } else {
                PreparationShape::Other
            }
        );
    }
    assert_eq!(
        [
            TraceLayout::rs1_value(),
            TraceLayout::rs2_value(),
            TraceLayout::rd_pre_value(),
            TraceLayout::ram_read_value(),
            TraceLayout::next_pc(),
            TraceLayout::inc_word()
        ],
        [0, 1, 2, 3, 4, 5]
    );
    assert_eq!(
        [
            TraceLayout::imm(),
            TraceLayout::fall_through_pc(),
            TraceLayout::pc_plus_imm(),
            TraceLayout::pc()
        ],
        [0, 1, 2, 3]
    );
}

// keep: (e) a weight on an unmapped column is refused, not dropped
#[test]
fn reduction_reads_the_last_bytecode_chunk_and_never_maps_unused_columns() {
    use binary_jolt_kernels::reduction::ReductionError;

    /// One cycle whose chunk and position digits are zero except digit 3 of the
    /// last bytecode chunk; every other source column is absent.
    struct LiteralCycle {
        widths: Vec<usize>,
        target: usize,
    }
    impl CycleSource for LiteralCycle {
        fn cycles(&self) -> usize {
            1
        }
        fn trace_words(&self) -> usize {
            6
        }
        fn trace_word(&self, _: usize, _: usize) -> u64 {
            0
        }
        fn bytecode_rows(&self) -> usize {
            1
        }
        fn bytecode_words(&self) -> usize {
            0
        }
        fn bytecode_word(&self, _: usize, _: usize) -> u64 {
            0
        }
        fn bytecode_index(&self, _: usize) -> usize {
            0
        }
        fn digit_columns(&self) -> usize {
            self.widths.len()
        }
        fn bits(&self, column: usize) -> usize {
            self.widths.get(column).copied().unwrap_or(0)
        }
        fn by_row(&self, _: usize) -> bool {
            false
        }
        fn digit(&self, column: usize, cycle: usize) -> Option<usize> {
            (cycle == 0 && self.bits(column) != 0).then_some(usize::from(column == self.target) * 3)
        }
        fn row_digit(&self, _: usize, _: usize) -> Option<usize> {
            None
        }
    }
    // Balanced (24, 24) ends its bytecode chunks [4, 4, 4, 3, 3, 3, 3] at
    // column 244 of the one sheet; columns 244..256 are unused.
    let layout = Layout::new(24, 24, 0).unwrap();
    assert_eq!(layout.used_columns(), 244);
    let columns = TraceLayout::new(&layout);
    let mut widths = vec![0; columns.digit_columns()];
    let digits = columns.bytecode_chunks().iter().chain(columns.ram_chunks());
    let positions = (0..columns.pos_digits()).filter_map(|digit| columns.pos(digit));
    for column in digits.copied().chain(positions) {
        widths[column] = columns.bits(column).unwrap();
    }
    let target = *columns.bytecode_chunks().last().unwrap();
    let trace = ValidatedTrace::new(Arc::new(LiteralCycle { widths, target })).unwrap();
    let mut weights = vec![F128::zero(); 256];
    // Digit 3 of the chunk starting at 237 is indicator column 239.
    weights[239] = F128::from_raw(7);
    // A weight on another column of the same chunk reads digit 1 or 2, which is unset.
    weights[237] = F128::from_raw(11);
    let tables = g_pass_digits(&trace, columns.column_map(), &[weights.clone()]).unwrap();
    assert_eq!(tables, vec![vec![F128::from_raw(7)]]);
    weights[246] = F128::from_raw(1);
    assert!(matches!(
        g_pass_digits(&trace, columns.column_map(), &[weights]),
        Err(ReductionError::Uncovered {
            weight: 0,
            column: 246
        })
    ));
}
