//! The stored-digit descriptor uses one physical rectangle per logical group.
//! A rectangle may wrap a record across multiple rows of the committed sheet.

use super::HostedRecordError;
use binary_jolt_arith::{FamilyKind, SHEET_COLUMNS};
use binary_jolt_verifier::stages::link::binary::descriptor::BinaryRecordShape;
use binary_jolt_verifier::statement::BinaryFamily;

pub(super) const LUT_FIELDS: usize = 7168;

/// Pointer reads use the auxiliary tile. Xgf128 also reads the high increment.
pub(super) fn read_tiles(shape: &BinaryRecordShape) -> Vec<usize> {
    let mut tiles = vec![1; shape.record_outputs()];
    if let Some(last) = tiles.last_mut().filter(|_| shape.is_gf()) {
        *last = 0;
    }
    tiles
}

pub(super) fn recipe(
    shape: &BinaryRecordShape,
    family: &BinaryFamily,
    rows: usize,
) -> Result<Vec<u64>, HostedRecordError> {
    let malformed = HostedRecordError::Shape("unsupported binary record geometry");
    let pointer = shape.pointer();
    let groups = shape.group_widths();
    let digits = pointer.chunks().len();
    if !(shape.is_gf() || shape.kind() == FamilyKind::CarrylessMultiply.code())
        || shape.kind() != family.kind
        || shape.records() != family.n as usize
        || shape.records() > 26
        || pointer.bits() > 26
        || pointer.is_affine()
        || shape.has_physical_tiles()
        || !(1..=12).contains(&digits)
        || pointer.aux_columns() > SHEET_COLUMNS
        || !rows.is_power_of_two()
        || rows > 1 << 27
        || groups.len() != family.rects.len()
    {
        return Err(malformed);
    }
    let mut words = vec![
        u64::from(shape.is_gf()),
        digits as u64,
        pointer.bits() as u64,
        pointer.aux_columns().div_ceil(64) as u64,
    ];
    for (i, (rect, width)) in family.rects.iter().zip(groups).enumerate() {
        if rect.log_columns > SHEET_COLUMNS.ilog2()
            || rect.log_rows > rows.ilog2()
            || rect.log_columns + rect.log_rows != width.ilog2() + family.n
        {
            return Err(HostedRecordError::Shape("binary rectangle dimensions"));
        }
        let cols = 1usize << rect.log_columns;
        let height = 1u64 << rect.log_rows;
        if rect.column > SHEET_COLUMNS - cols || rect.row > rows as u64 - height {
            return Err(HostedRecordError::Shape("binary rectangle bounds"));
        }
        if family.rects[..i].iter().any(|prev| {
            rect.column < prev.column + (1usize << prev.log_columns)
                && prev.column < rect.column + cols
                && rect.row < prev.row + (1u64 << prev.log_rows)
                && prev.row < rect.row + height
        }) {
            return Err(HostedRecordError::Shape("overlapping binary rectangles"));
        }
        words.extend([
            rect.row,
            rect.column as u64,
            u64::from(rect.log_columns),
            u64::from(width.ilog2()),
        ]);
    }
    for chunk in pointer.chunks() {
        let width = chunk.bits.len();
        if !(1..=5).contains(&width)
            || chunk.columns.len() != 1usize << width
            || !chunk.columns.start.is_multiple_of(chunk.columns.len())
            || chunk.columns.end > pointer.aux_columns()
            || !pointer.needs_mirror(chunk)
        {
            return Err(HostedRecordError::Shape("binary stored pointer"));
        }
        words.extend([
            chunk.bits.start as u64,
            width as u64,
            chunk.columns.start as u64,
        ]);
    }
    words.extend(read_tiles(shape).into_iter().map(|tile| tile as u64));
    Ok(words)
}
