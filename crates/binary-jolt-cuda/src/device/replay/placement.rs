//! Compile the canonical commitment rectangles for binary records.
use super::ReplayError;
use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_arith::{FamilyKind, SHEET_COLUMNS};
use binary_jolt_verifier::stages::link::binary::descriptor::BinaryRecordShape;
use binary_jolt_verifier::statement::BinaryFamily;

pub(super) struct PlacementPlan {
    pub(super) stride: usize,
    pub(super) recipe: Vec<u64>,
    pub(super) capacity: u64,
}

impl PlacementPlan {
    pub(super) fn new(
        shape: BinaryRecordShape,
        family: &BinaryFamily,
        rows: usize,
    ) -> Result<Self, ReplayError> {
        let capacity = shape
            .physical_capacity(&family.rects)
            .map_err(|_| ReplayError::LaunchGeometry)?;
        if shape.slots() != 0 || family.kind != shape.kind() || family.n as usize != shape.records()
        {
            return Err(ReplayError::LaunchGeometry);
        }
        let widths = shape.group_widths();
        let mut stride = 0;
        let group_offsets = widths
            .iter()
            .map(|width| {
                let offset = stride;
                stride += width.div_ceil(64);
                offset
            })
            .collect::<Vec<_>>();
        let pointer = shape.pointer();
        let aux = *group_offsets.last().ok_or(ReplayError::LaunchGeometry)?;
        let mut recipe = vec![
            aux as u64,
            pointer.first_digit() as u64,
            pointer.chunks().len() as u64,
            0,
        ];
        let header = recipe.len();
        for word in shape.word_layouts() {
            if !word.columns.start.is_multiple_of(64) || !word.columns.len().is_multiple_of(64) {
                return Err(ReplayError::LaunchGeometry);
            }
            let group = group_offsets
                .get(word.group)
                .ok_or(ReplayError::LaunchGeometry)?;
            recipe.extend(
                word.columns
                    .step_by(64)
                    .map(|column| (group + column / 64) as u64),
            );
        }
        if !matches!(
            FamilyKind::from_code(shape.kind()),
            Some(FamilyKind::GfMultiply | FamilyKind::CarrylessMultiply)
        ) || recipe.len() - header != 1
            || !shape.flag_columns().is_empty()
        {
            return Err(ReplayError::LaunchGeometry);
        }
        for chunk in pointer.chunks() {
            recipe.extend([
                chunk.bits.start as u64,
                (pointer.radix(chunk) - 1) as u64,
                chunk.columns.start as u64,
            ]);
        }
        let runs = recipe.len();
        Self::compile_runs(&shape, family, &group_offsets, capacity, rows, &mut recipe)?;
        recipe[3] = ((recipe.len() - runs) / 7) as u64;
        Ok(Self {
            stride,
            recipe,
            capacity,
        })
    }

    fn compile_runs(
        shape: &BinaryRecordShape,
        family: &BinaryFamily,
        offsets: &[usize],
        capacity: u64,
        rows: usize,
        recipe: &mut Vec<u64>,
    ) -> Result<(), ReplayError> {
        let widths = shape.physical_group_widths();
        let spans = capacity.count_ones() as usize;
        if spans == 0
            || capacity > u64::from(u32::MAX)
            || widths.len() * spans != family.rects.len()
        {
            return Err(ReplayError::LaunchGeometry);
        }
        let groups = family.rects.chunks_exact(spans);
        for (tile, (width, rects)) in widths.into_iter().zip(groups).enumerate() {
            for (rect, (_, log)) in rects.iter().zip(ranges(capacity)) {
                if rect
                    .checked_end()
                    .is_none_or(|(right, top)| right > SHEET_COLUMNS || top > rows as u64)
                    || rect.log_columns.checked_add(rect.log_rows) != Some(width.ilog2() + log)
                {
                    return Err(ReplayError::LaunchGeometry);
                }
            }
            let mut local = 0;
            while local < width {
                let source = shape.physical_source(tile, local);
                let max = source.map_or(64, |(_, column)| 64 - column % 64);
                let count = 1
                    + (1..(width - local).min(max))
                        .take_while(|&delta| {
                            shape.physical_source(tile, local + delta)
                                == source.map(|(group, column)| (group, column + delta))
                        })
                        .count();
                let source = source.map_or(u64::MAX, |(group, column)| {
                    (offsets[group] * 64 + column) as u64
                });
                for (rect, (first, log)) in rects.iter().zip(ranges(capacity)) {
                    // Keep the seven-word run. Its first two high halves select
                    // the rank span for a segmented tile.
                    recipe.extend([
                        count as u64 | (first << 32),
                        width as u64 | (1u64 << (32 + log)),
                        local as u64,
                        source,
                        rect.column as u64,
                        rect.row,
                        u64::from(rect.log_columns),
                    ]);
                }
                local += count;
            }
        }
        Ok(())
    }
}
