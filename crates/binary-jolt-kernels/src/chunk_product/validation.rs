use super::{ChunkProductError, MAX_RAM_CHUNKS};
use binary_jolt_arith::MAX_CHUNKS;
use jolt_field::F128;
use std::alloc::Layout;

pub(super) fn check_points(
    widths: &[usize],
    points: &[Vec<F128>],
) -> Result<usize, ChunkProductError> {
    let d = widths.len();
    if !(1..=MAX_RAM_CHUNKS).contains(&d) {
        return Err(ChunkProductError::Columns { columns: d });
    }
    check_dimensions(widths, points)
}

pub(super) fn check_address_points(
    widths: &[usize],
    points: &[Vec<F128>],
) -> Result<usize, ChunkProductError> {
    let d = widths.len();
    if !(1..=MAX_CHUNKS).contains(&d) {
        return Err(ChunkProductError::AddressColumns { columns: d });
    }
    check_dimensions(widths, points)
}

fn check_dimensions(widths: &[usize], points: &[Vec<F128>]) -> Result<usize, ChunkProductError> {
    let d = widths.len();
    if points.len() != d {
        return Err(ChunkProductError::PointCount {
            expected: d,
            actual: points.len(),
        });
    }
    for (column, (point, &expected)) in points.iter().zip(widths).enumerate() {
        if point.len() != expected {
            return Err(ChunkProductError::PointLength {
                column,
                expected,
                actual: point.len(),
            });
        }
    }
    Ok(d)
}

pub(super) fn checked_len<T>(
    elements: Option<usize>,
    buffer: &'static str,
) -> Result<usize, ChunkProductError> {
    let elements = elements.ok_or(ChunkProductError::AllocationSize { buffer })?;
    let _layout =
        Layout::array::<T>(elements).map_err(|_| ChunkProductError::AllocationSize { buffer })?;
    Ok(elements)
}
