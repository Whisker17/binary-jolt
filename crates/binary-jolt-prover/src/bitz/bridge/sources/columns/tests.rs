#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "fixed-size native fixture columns and intentional cache mutations"
)]

use super::{ColumnValues, NativeKind};
use crate::bitz::bridge::native::NativeColumns;
use crate::witness_fixtures::support::{self as fixture, Program};
use binary_jolt_arith::{Chunk, Variant, SHEET_COLUMNS};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_verifier::bitz::bridge::claims::{Below, SourceId};
use binary_jolt_verifier::bitz::bridge::reads::Read;
use binary_jolt_verifier::points::WordLift;
use jolt_field::F128;
use std::sync::Arc;

#[test]
fn native_inc_reuse_requires_the_same_generated_column() {
    let (_, _, current) = fixture::counting_loop();
    let (_, _, foreign) = fixture::program_fixture(Program::ShiftXor, 6);
    assert_eq!(current.cycle_count(), foreign.cycle_count());
    let current = Arc::new(current);
    let foreign_witness = Arc::new(foreign);
    let trace = fixture::narrow(&current).view();
    let cycles = current.cycle_count();
    let native = ColumnValues::native(&current, cycles, NativeKind::read(Read::Inc));
    let foreign = ColumnValues::native(&foreign_witness, cycles, NativeKind::read(Read::Inc));
    let expected_foreign: Vec<_> = foreign_witness
        .bits()
        .iter()
        .take(cycles)
        .map(|row| foreign_witness.layout().inc(row))
        .collect();
    assert!((0..cycles).any(|cycle| native.word(cycle) != foreign.word(cycle)));
    assert!(native.native_for(NativeKind::read(Read::Inc), trace));
    assert!(!foreign.native_for(NativeKind::read(Read::Inc), trace));
    assert_eq!(
        (0..cycles)
            .map(|cycle| foreign.word(cycle))
            .collect::<Vec<_>>(),
        expected_foreign
    );
    assert_eq!(foreign.to_vec(), expected_foreign);
    assert!(!foreign.native_for(NativeKind::read(Read::Inc), trace));

    let word = TraceLayout::rs1_value();
    let native_word = ColumnValues::native(&current, cycles, NativeKind::Word(word));
    let foreign_word = ColumnValues::native(&foreign_witness, cycles, NativeKind::Word(word));
    assert!((0..cycles).any(|cycle| native_word.word(cycle) != foreign_word.word(cycle)));
    assert!(native_word.native_for(NativeKind::Word(word), trace));
    assert!(!foreign_word.native_for(NativeKind::Word(word), trace));
    assert!(!native_word.native_for(NativeKind::Word(TraceLayout::rs2_value()), trace));
    let native_output = ColumnValues::native(
        &current,
        cycles,
        NativeKind::affine(SourceId::RdOut).unwrap(),
    );
    let foreign_output = ColumnValues::native(
        &foreign_witness,
        cycles,
        NativeKind::affine(SourceId::RdOut).unwrap(),
    );
    assert!(native_output.native_for(NativeKind::affine(SourceId::RdOut).unwrap(), trace));
    assert!(!foreign_output.native_for(NativeKind::affine(SourceId::RdOut).unwrap(), trace));

    let materialized = native.clone();
    let _ = materialized.to_vec();
    assert!(!materialized.native_for(NativeKind::read(Read::Inc), trace));
    let mut modified = ColumnValues::native(&current, cycles, NativeKind::read(Read::Inc));
    modified[0] ^= 1;
    assert!(!modified.native_for(NativeKind::read(Read::Inc), trace));
    let other_kind =
        ColumnValues::native(&current, cycles, NativeKind::Word(TraceLayout::inc_word()));
    assert!(!other_kind.native_for(NativeKind::read(Read::Inc), trace));
    assert!(
        !ColumnValues::native(&current, cycles / 2, NativeKind::read(Read::Inc))
            .native_for(NativeKind::read(Read::Inc), trace)
    );

    let mut supplied = current.as_ref().clone();
    Arc::make_mut(&mut supplied.bits)[0][0] ^= 1;
    let supplied_witness = Arc::new(supplied);
    let supplied = ColumnValues::native(&supplied_witness, cycles, NativeKind::read(Read::Inc));
    assert_ne!(supplied.word(0), current.layout().inc(&current.bits()[0]));
    assert!(!supplied.native_for(NativeKind::read(Read::Inc), trace));
    assert!(!ColumnValues::native(
        &supplied_witness,
        cycles,
        NativeKind::affine(SourceId::RdOut).unwrap()
    )
    .native_for(NativeKind::affine(SourceId::RdOut).unwrap(), trace));
}

#[test]
fn native_bit_aliases_require_the_same_uncached_rows() {
    let (_, _, witness) = fixture::counting_loop();
    let (_, _, foreign) = fixture::counting_loop();
    let witness = Arc::new(witness);
    let foreign = Arc::new(foreign);
    let cycles = witness.cycle_count();
    assert_eq!(cycles, foreign.cycle_count());
    for column in [
        witness.layout().jalr_low_bit(),
        witness.layout().keys_differ(),
    ] {
        let native = ColumnValues::native(&witness, cycles, NativeKind::read(Read::Column(column)));
        assert!(native.same_native_bit(&native.clone(), column));
        let same_rows =
            ColumnValues::native(&witness, cycles, NativeKind::read(Read::Column(column)));
        assert!(native.same_native_bit(&same_rows, column));
        let other_rows =
            ColumnValues::native(&foreign, cycles, NativeKind::read(Read::Column(column)));
        assert!(!native.same_native_bit(&other_rows, column));
        assert!(!native.same_native_bit(&same_rows, column + 1));
        assert!(!native.same_native_bit(
            &ColumnValues::native(&witness, cycles / 2, NativeKind::read(Read::Column(column))),
            column,
        ));

        let mut altered = witness.as_ref().clone();
        assert!(altered.id.same(&witness.id));
        Arc::make_mut(&mut altered.bits)[0][column / 64] ^= 1 << (column % 64);
        let altered = ColumnValues::native(
            &Arc::new(altered),
            cycles,
            NativeKind::read(Read::Column(column)),
        );
        assert_ne!(native.word(0), altered.word(0));
        assert!(!native.same_native_bit(&altered, column));

        let materialized =
            ColumnValues::native(&witness, cycles, NativeKind::read(Read::Column(column)));
        let _ = materialized.to_vec();
        assert!(!native.same_native_bit(&materialized, column));
        let mut modified =
            ColumnValues::native(&witness, cycles, NativeKind::read(Read::Column(column)));
        modified[0] ^= 1;
        assert!(!native.same_native_bit(&modified, column));
        let copied: ColumnValues = (0..cycles).map(|cycle| native.word(cycle)).collect();
        assert!(!native.same_native_bit(&copied, column));
        let sparse = ColumnValues::sparse(
            cycles,
            (0..cycles)
                .filter_map(|cycle| (native.word(cycle) != 0).then_some((cycle, 1)))
                .collect(),
        );
        assert!(!native.same_native_bit(&sparse, column));
    }
}

#[test]
fn packed_bit_projections_preserve_sheet_word_and_backing_identity() {
    let (_, _, mut witness) = fixture::counting_loop();
    let cycles = witness.cycle_count();
    let mut rows = witness.bits().to_vec();
    rows.resize(2 * cycles, rows[0]);
    for (index, row) in rows.iter_mut().enumerate() {
        for (word, value) in row.iter_mut().enumerate() {
            *value = (index as u64).wrapping_mul(0x1234_5678_9abc_def1) ^ (u64::MAX >> word);
        }
    }
    witness.bits = rows.clone().into();
    let witness = Arc::new(witness);
    let columns = [
        0,
        6,
        63,
        64,
        SHEET_COLUMNS - 1,
        SHEET_COLUMNS,
        SHEET_COLUMNS + 6,
    ];
    let values: Vec<_> = columns
        .iter()
        .map(|&column| {
            ColumnValues::native(&witness, cycles, NativeKind::read(Read::Column(column)))
        })
        .collect();
    let projections: Vec<_> = values
        .iter()
        .zip(columns)
        .map(|(values, column)| values.packed_bit(column).unwrap())
        .collect();
    assert!(projections[0].same_word(&projections[1]));
    assert!(projections[0].same_word(&projections[2]));
    assert!(!projections[2].same_word(&projections[3]));
    assert!(!projections[0].same_word(&projections[5]));
    assert!(projections[5].same_word(&projections[6]));
    for (index, (&column, projection)) in columns.iter().zip(&projections).enumerate() {
        for cycle in 0..cycles {
            let row = &rows[(column / SHEET_COLUMNS) * cycles + cycle];
            assert_eq!(
                (projection.word(cycle) >> projection.bit()) & 1,
                (row[(column % SHEET_COLUMNS) / 64] >> (column % 64)) & 1
            );
            assert_eq!(
                values[index].word(cycle),
                (projection.word(cycle) >> projection.bit()) & 1
            );
        }
    }
    let mut foreign = witness.as_ref().clone();
    foreign.bits = rows.into();
    let foreign = Arc::new(foreign);
    let foreign_values = ColumnValues::native(&foreign, cycles, NativeKind::read(Read::Column(0)));
    assert!(!projections[0].same_word(&foreign_values.packed_bit(0).unwrap()));
    assert!(values[0].packed_bit(1).is_none());
    assert!(ColumnValues::native(
        &witness,
        cycles,
        NativeKind::read(Read::Column(2 * SHEET_COLUMNS))
    )
    .packed_bit(2 * SHEET_COLUMNS)
    .is_none());
    let truncated = ColumnValues::native(&witness, cycles / 2, NativeKind::read(Read::Column(0)));
    assert!(!projections[0].same_word(&truncated.packed_bit(0).unwrap()));
    let cached = ColumnValues::native(&witness, cycles, NativeKind::read(Read::Column(0)));
    let _ = cached.to_vec();
    assert!(cached.packed_bit(0).is_none());
    let mut mutated = ColumnValues::native(&witness, cycles, NativeKind::read(Read::Column(0)));
    mutated[0] ^= 1;
    assert!(mutated.packed_bit(0).is_none());
    assert!(ColumnValues::from(vec![0; cycles]).packed_bit(0).is_none());
}

#[test]
fn affine_packed_words_and_field_lifts_follow_the_catalogue_operands() {
    let (_, _, witness) = fixture::counting_loop();
    let relation = SourceId::RdOut.affine().unwrap();
    for supplied in [false, true] {
        let mut witness = witness.clone();
        if supplied {
            for (cycle, row) in Arc::make_mut(&mut witness.bits).iter_mut().enumerate() {
                row[0] ^= 0x1234_5678_9abc_def0u64.rotate_left(cycle as u32);
            }
        }
        let columns = NativeColumns::new(
            &witness,
            witness.cycle_count().ilog2() as usize,
            &[relation.native(), SourceId::RdOut],
            &relation.reads(),
        )
        .unwrap();
        let cycles = [3, 0, 3, 1];
        for source in &columns.sources {
            let mut values = source.values.clone();
            let mut gathered = [0; 4];
            values.gather(&cycles, &mut gathered);
            assert_eq!(gathered, cycles.map(|cycle| values.word(cycle)));
            values[3] ^= 1;
            values.gather(&cycles, &mut gathered);
            assert_eq!(gathered, cycles.map(|cycle| values.word(cycle)));
        }
        let mut points: Vec<Vec<_>> = (0..64)
            .map(|vertex| {
                (0..6)
                    .map(|bit| F128::from_raw((vertex >> bit) & 1))
                    .collect()
            })
            .collect();
        points.push(
            (0..6)
                .map(|bit| F128::from_raw(0x9876 + 137 * bit))
                .collect(),
        );
        for point in points {
            let lift = WordLift::new(&point).unwrap();
            for cycle in 0..witness.cycle_count() {
                let read = columns.reads.columns[0].values.word(cycle);
                let read = match columns.reads.columns[0].read {
                    Read::Inc => lift.evaluate(read),
                    Read::Column(_) => F128::from_raw(u128::from(read)),
                };
                let expected =
                    relation.evaluate(lift.evaluate(columns.sources[0].values.word(cycle)), read);
                assert_eq!(
                    lift.evaluate(columns.sources[1].values.word(cycle)),
                    expected
                );
            }
        }
    }
}

#[test]
fn supplied_dense_clones_share_the_buffer_until_mutated() {
    let values = vec![3, 0, 9, 1];
    let backing = values.as_ptr();
    let mut supplied = ColumnValues::from(values);
    let registered = supplied.clone();
    assert_eq!(registered.as_ptr(), backing);
    supplied[2] ^= 3;
    assert_ne!(supplied.as_ptr(), registered.as_ptr());
    assert_eq!(registered.word(2), 9);
    assert_eq!(supplied.word(2), 10);
}

// keep: (c) gathers agree with decoding the committed rows, including a supplied fetch that differs from replay
#[test]
fn gather_uses_the_current_bytecode_and_bit_columns() {
    let (_, _, mut witness) = fixture::counting_loop();
    let cycles = witness.cycle_count();
    let sources = [
        SourceId::Advice,
        SourceId::Imm,
        SourceId::Branch,
        SourceId::KeysDiffer,
    ];
    let indices = (0..cycles).rev().chain([0, 0]).collect::<Vec<_>>();
    for supplied in [false, true] {
        if supplied {
            let layout = witness.layout().clone();
            let rows = witness.bytecode().rows();
            let original = layout.bytecode_index(&witness.bits()[0]) as usize;
            let other = rows
                .iter()
                .position(|row| row.variant.is_some() && row.imm != rows[original].imm)
                .unwrap();
            layout
                .write_bytecode_index(&mut Arc::make_mut(&mut witness.bits)[0], other as u64)
                .unwrap();
        }
        let columns = NativeColumns::new(&witness, cycles.ilog2() as usize, &sources, &[]).unwrap();
        for column in columns.sources {
            let mut output = vec![0; indices.len()];
            column.values.gather(&indices, &mut output);
            assert!(output
                .iter()
                .zip(&indices)
                .all(|(&value, &i)| value == column.values.word(i)));
            assert_eq!(column.values.retained_bytes(), 0);
        }
    }
}

#[test]
fn branch_reader_validates_fetches_after_the_requested_prefix() {
    use crate::error::BinaryJoltProverError;

    let (_, _, mut witness) = fixture::counting_loop();
    let layout = witness.layout().clone();
    let log_T = witness.cycle_count().ilog2() as usize - 1;
    let cycle = 1 << log_T;
    let columns = NativeColumns::new(&witness, log_T, &[SourceId::Branch], &[]).unwrap();
    let values = &columns.sources[0].values;
    for (i, row) in witness.bits()[..cycle].iter().enumerate() {
        let fetched = layout.bytecode_index(row) as usize;
        let branch = witness.bytecode().rows()[fetched].variant == Some(Variant::BLT);
        assert_eq!(values.word(i), u64::from(branch));
    }
    assert_eq!(values.retained_bytes(), 0);

    let index = witness
        .bytecode()
        .rows()
        .iter()
        .position(|row| row.variant.is_none())
        .unwrap() as u64;
    layout
        .write_bytecode_index(&mut Arc::make_mut(&mut witness.bits)[cycle], index)
        .unwrap();
    assert!(matches!(
        NativeColumns::new(&witness, log_T, &[SourceId::Branch], &[]),
        Err(BinaryJoltProverError::InvalidBytecode { cycle: got, index: invalid })
            if got == cycle && invalid == index
    ));
}

#[test]
fn native_positions_read_the_linear_pos_digit_and_its_one_hot_word() {
    let (_, _, mut witness) = fixture::program_fixture(Program::ByteCopy, 6);
    let layout = witness.layout().clone();
    let cycles = witness.cycle_count();
    let rows = |chunk: Chunk| usize::from(chunk.start()) / SHEET_COLUMNS * cycles;
    // Every digit on valid rows, then rows with two indicators set past cycle 16.
    for (index, chunk) in layout.pos_ra().into_iter().enumerate() {
        let bits = Arc::make_mut(&mut witness.bits);
        for cycle in 0..cycles {
            let row = &mut bits[rows(chunk) + cycle];
            let digit = ((cycle + 3 * index) % (chunk.indicators() + 1)) as u8;
            chunk.write_digit(row, digit).unwrap();
            if cycle >= 16 {
                let other = 1 + (digit as usize + cycle / 8) % chunk.indicators();
                let column = usize::from(chunk.start()) % SHEET_COLUMNS + other - 1;
                row[column / 64] |= 1 << (column % 64);
            }
        }
    }
    let sources: Vec<_> = (0..2)
        .map(|u| Below::new(u).unwrap())
        .flat_map(|u| [SourceId::Position(u), SourceId::PositionOneHot(u)])
        .collect();
    let columns = NativeColumns::new(&witness, cycles.ilog2() as usize, &sources, &[]).unwrap();
    for (index, chunk) in layout.pos_ra().into_iter().enumerate() {
        let [position, one_hot] = [0, 1].map(|form| &columns.sources[2 * index + form].values);
        for cycle in 0..cycles {
            let row = &witness.bits()[rows(chunk) + cycle];
            let linear = (0..chunk.bits()).fold(0, |digit, bit| {
                digit | u64::from(chunk.digit_bit(row, bit).unwrap()) << bit
            });
            assert_eq!(position.word(cycle), linear);
            if let Ok(digit) = chunk.checked_digit(row) {
                assert_eq!(linear, u64::from(digit));
                assert_eq!(one_hot.word(cycle), 1 << digit);
            }
        }
    }
}
