use binary_jolt_arith::family::binary::GfRecord;
use binary_jolt_arith::family::planner::{compile, Mode, PointerKind, Shape};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::BitsRow;
use binary_jolt_prover::stages::link::{binary::BinaryRecordTable, RecordPrepareError};
use binary_jolt_verifier::stages::link::binary::BinaryRecordShape;
use jolt_verifier::VerifierError;

const EXTERIOR: BitsRow = [0x5555_5555_5555_5555; 4];

fn planned_fixture() -> (BinaryRecordShape, Vec<Rect>, Vec<BitsRow>) {
    let model = Shape {
        trace_bits: 6,
        bytecode_bits: 6,
        ram_bits: 6,
        families: vec![(PointerKind::F128, 1)],
        fixed: Vec::new(),
    };
    let plan = compile(&model, 2, 2, &[(2, Mode::Natural)]).unwrap();
    let shape = BinaryRecordShape::from_choice(1, 1, 6, &plan.choices[0]).unwrap();
    let mut row = 0;
    let rects = shape
        .physical_group_widths()
        .into_iter()
        .map(|width| {
            let size = (width * 2).ilog2();
            let log_columns = size.min(4);
            let rect = Rect {
                column: 60,
                row,
                log_columns,
                log_rows: size - log_columns,
            };
            row += 1 << rect.log_rows;
            rect
        })
        .collect();
    let rows = vec![EXTERIOR; row as usize];
    (shape, rects, rows)
}

// keep: (c) narrow writes clear holes and preserve every exterior cell
#[test]
fn binary_record_writes_preserve_cells_outside_narrow_rectangles() {
    let (shape, rects, mut rows) = planned_fixture();
    let mut table = BinaryRecordTable::gf(&[], &shape).unwrap();
    for group in &mut table.groups {
        for record in 0..group.len() {
            for column in 0..group.width() {
                group
                    .set(record, column, (record + 3 * column) % 5 < 2)
                    .unwrap();
            }
        }
    }
    let mut expected = rows.clone();
    let mut cleared_hole = false;
    for (tile, (rect, width)) in rects.iter().zip(shape.physical_group_widths()).enumerate() {
        for record in 0..2 {
            for offset in 0..width {
                let (column, row) = rect.cell((record * width + offset) as u64);
                let limb = &mut expected[row as usize][column / 64];
                let mask = 1 << (column % 64);
                let value = if let Some((group, column)) = shape.physical_source(tile, offset) {
                    table.groups[group].bit(record, column).unwrap()
                } else {
                    cleared_hole |= *limb & mask != 0;
                    false
                };
                *limb = (*limb & !mask) | (u64::from(value) * mask);
            }
        }
    }
    assert!(cleared_hole);
    table.write(&mut rows, &shape, &rects).unwrap();
    for (row, (actual, expected)) in rows.iter().zip(expected).enumerate() {
        assert_eq!(*actual, expected, "commitment row {row}");
    }
}

// keep: (e) a count mismatch fails before changing any row
#[test]
fn binary_record_writer_rejects_mismatched_record_count() {
    let (shape, rects, mut rows) = planned_fixture();
    let single = BinaryRecordShape::new(1, 0, shape.pointer().clone()).unwrap();
    let record = GfRecord::new(10, 0, [1, 1], 0).unwrap();
    let table = BinaryRecordTable::gf(&[record], &single).unwrap();
    let result = table.write(&mut rows, &shape, &rects);
    assert!(matches!(
        result,
        Err(RecordPrepareError::Verifier(VerifierError::StageClaimSumcheckFailed {
            stage,
            reason
        })) if stage == "memory.bytecode:RecordCheck" && reason == "binary table dimensions"
    ));
    assert!(rows.iter().all(|row| *row == EXTERIOR));
}
