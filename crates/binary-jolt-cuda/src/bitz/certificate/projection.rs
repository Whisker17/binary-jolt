//! Challenge-ready projections onto original committed indicator cells.

use binary_jolt_arith::family::pointer::packed::RecordSpan;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::SHEET_COLUMNS;
use jolt_field::F128;
use std::ops::Range;

use crate::error::CudaError;

use super::MAX_TABLES;

/// Adjacent low- and high-coordinate equality factors in low-first order.
pub struct EqualityFactors {
    pub low: Vec<F128>,
    pub high: Vec<F128>,
}

impl EqualityFactors {
    pub(crate) fn size(&self) -> Result<usize, CudaError> {
        if !self.low.len().is_power_of_two() || !self.high.len().is_power_of_two() {
            return Err(CudaError::LaunchGeometry);
        }
        self.low
            .len()
            .checked_mul(self.high.len())
            .ok_or(CudaError::LaunchGeometry)
    }

    pub(crate) fn raw(&self) -> impl Iterator<Item = u128> + '_ {
        self.low
            .iter()
            .chain(&self.high)
            .map(|value| value.to_raw())
    }

    pub(crate) fn append_split(
        &self,
        values: &mut Vec<u128>,
    ) -> Result<(usize, [u64; 3]), CudaError> {
        let size = self.size()?;
        let low = self.low.len();
        let offset = values.len();
        values.extend(self.raw());
        Ok((size, [offset as u64, (low - 1) as u64, low.ilog2().into()]))
    }
}

/// A class-local window whose high equality factor reads row `(record - first) >> high_shift`.
#[derive(Clone, Copy, Debug)]
pub struct RecordWindow {
    pub first: usize,
    pub end: usize,
    pub low_records: usize,
    pub high_shift: usize,
}

/// Uses of one equality functional with coefficients folded at the word-bit point.
pub struct WeightGroup {
    pub equality: EqualityFactors,
    pub windows: Vec<WeightWindow>,
}

pub struct WeightWindow {
    pub first: usize,
    pub coefficients: Vec<F128>,
}

pub struct CertificateProjection {
    pub live: usize,
    pub equality: EqualityFactors,
    pub constants: Vec<F128>,
    pub coverage: F128,
    pub spans: Vec<RecordSpan>,
    pub supports: Vec<Vec<(usize, F128)>>,
    pub weights: Vec<WeightGroup>,
}

pub(super) struct ProjectionWire {
    pub(super) indices: Vec<u64>,
    pub(super) values: Vec<u128>,
}

impl ProjectionWire {
    pub(super) fn new(
        projection: CertificateProjection,
        rows: usize,
        committed_rows: usize,
        columns: usize,
    ) -> Result<Self, CudaError> {
        if projection.live > rows
            || projection.constants.len().checked_add(3) != Some(columns)
            || columns > MAX_TABLES
            || projection.spans.is_empty()
        {
            return Err(CudaError::LaunchGeometry);
        }
        let mut wire = Self {
            indices: Vec::new(),
            values: projection.constants.into_iter().map(F128::to_raw).collect(),
        };
        wire.values.push(projection.coverage.to_raw());
        let (eq_size, eq) = projection.equality.append_split(&mut wire.values)?;
        if eq_size != rows {
            return Err(CudaError::LaunchGeometry);
        }
        wire.indices.extend([
            projection.live as u64,
            projection.spans.len() as u64,
            projection.weights.len() as u64,
        ]);
        wire.indices.extend(eq);
        for span in projection.spans {
            let range = |start, log| {
                let start = usize::try_from(start).ok()?;
                let len = 1usize.checked_shl(log)?;
                Some(start..start.checked_add(len)?)
            };
            let ranks = range(span.first, span.log_records)
                .filter(|range| range.end <= rows && range.start % range.len() == 0)
                .ok_or(CudaError::LaunchGeometry)?;
            let supports = range(span.offset, span.log_width)
                .and_then(|range| projection.supports.get(range))
                .ok_or(CudaError::LaunchGeometry)?;
            wire.block(span.rect, ranks, supports, committed_rows, columns - 3)?;
        }
        pack_weight_groups(
            &mut wire.indices,
            &mut wire.values,
            &projection.weights,
            rows,
        )?;
        Ok(wire)
    }

    fn block(
        &mut self,
        rect: Rect,
        ranks: Range<usize>,
        supports: &[Vec<(usize, F128)>],
        committed_rows: usize,
        reads: usize,
    ) -> Result<(), CudaError> {
        let height = 1usize
            .checked_shl(rect.log_rows)
            .ok_or(CudaError::LaunchGeometry)?;
        let width = 1usize
            .checked_shl(rect.log_columns)
            .ok_or(CudaError::LaunchGeometry)?;
        let indicators = supports.len();
        if rect
            .column
            .checked_add(width)
            .is_none_or(|end| end > SHEET_COLUMNS)
            || usize::try_from(rect.row)
                .ok()
                .and_then(|row| row.checked_add(height))
                .is_none_or(|end| end > committed_rows)
            || !indicators.is_power_of_two()
            || height
                .checked_mul(width)
                .is_none_or(|cells| Some(cells) != ranks.len().checked_mul(indicators))
        {
            return Err(CudaError::LaunchGeometry);
        }
        let start = self.indices.len();
        self.indices.extend([
            rect.row,
            rect.column as u64,
            u64::from(rect.log_columns),
            u64::from(indicators.ilog2()),
            0,
            ranks.start as u64,
            ranks.end as u64,
        ]);
        let offsets = self.indices.len();
        let offsets_end = offsets
            .checked_add(indicators)
            .and_then(|last| last.checked_add(1))
            .ok_or(CudaError::LaunchGeometry)?;
        self.indices.resize(offsets_end, 0);
        let value_start = self.values.len();
        self.indices.push(value_start as u64);
        for (local, support) in supports.iter().enumerate() {
            self.indices[offsets + local] = (self.values.len() - value_start) as u64;
            for &(read, coefficient) in support {
                if read >= reads {
                    return Err(CudaError::LaunchGeometry);
                }
                self.indices.push(read as u64);
                self.values.push(coefficient.to_raw());
            }
        }
        self.indices[offsets_end - 1] = (self.values.len() - value_start) as u64;
        self.indices[start + 4] = self.indices.len() as u64;
        Ok(())
    }
}

pub(crate) fn pack_weight_groups(
    indices: &mut Vec<u64>,
    values: &mut Vec<u128>,
    groups: &[WeightGroup],
    rows: usize,
) -> Result<(), CudaError> {
    for group in groups {
        let (size, equality) = group.equality.append_split(values)?;
        indices.extend(equality);
        let low = group
            .windows
            .first()
            .map_or(0, |window| window.coefficients.len());
        if !low.is_power_of_two() {
            return Err(CudaError::LaunchGeometry);
        }
        let span = low.checked_mul(size).ok_or(CudaError::LaunchGeometry)?;
        let mut windows = group.windows.iter().collect::<Vec<_>>();
        windows.sort_unstable_by_key(|window| window.first);
        // The second header word is the kernel's window kind; 0 selects aligned windows.
        indices.extend([windows.len() as u64, 0, low as u64, span as u64]);
        for window in windows {
            if window.coefficients.len() != low
                || !window.first.is_multiple_of(span)
                || window.first.checked_add(span).is_none_or(|end| end > rows)
            {
                return Err(CudaError::LaunchGeometry);
            }
            indices.extend([window.first as u64, values.len() as u64]);
            values.extend(window.coefficients.iter().map(|value| value.to_raw()));
        }
    }
    Ok(())
}
