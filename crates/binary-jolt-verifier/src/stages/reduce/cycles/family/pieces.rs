//! One tensor read per allocated rank span, in column-major placement order.

use super::{RecordPoints, RecordWindows, TensorRead, Window};
use binary_jolt_arith::family::capacity::spans;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::SHEET_COLUMNS;
use jolt_field::{One, F128};
use std::sync::Arc;

pub(crate) struct RecordPieces {
    records: Arc<RecordWindows>,
    scales: Arc<Vec<F128>>,
}

impl RecordPieces {
    /// Recover the common height from one placed column span. Admission compares
    /// the ordered pieces of every segment against the declared shape.
    pub(crate) fn height(rects: &[Rect], width: usize, records: usize) -> Option<u64> {
        let mut capacity = 0u64;
        let mut previous = u64::BITS;
        for rect in rects {
            let log = rect
                .log_columns
                .checked_add(rect.log_rows)?
                .checked_sub(u32::try_from(width).ok()?)?;
            if log >= previous {
                return None;
            }
            previous = log;
            capacity |= 1u64 << log;
        }
        (capacity.checked_sub(1)?.bit_width() as usize == records).then_some(capacity)
    }

    pub(crate) fn new(capacity: u64, point: Vec<F128>, rects: &[Rect]) -> Option<Self> {
        let count = capacity.count_ones() as usize;
        if point.len() > usize::BITS as usize
            || capacity.checked_sub(1)?.bit_width() as usize != point.len()
            || !rects.len().is_multiple_of(count)
        {
            return None;
        }
        let mut scales = Vec::with_capacity(count);
        if count == 1 {
            scales.push(F128::one());
        } else {
            // The next span takes the one branch where this span took zero.
            // Consume each high coordinate once, from most to least significant.
            let mut remaining = point.as_slice();
            let mut prefix = F128::one();
            for log in spans(capacity) {
                let (low, high) = remaining.split_at_checked(log as usize)?;
                let (&bit, zeros) = high.split_first()?;
                for &x in zeros {
                    prefix *= F128::one() + x;
                }
                let next = prefix * bit;
                scales.push(prefix + next);
                prefix = next;
                remaining = low;
            }
        }
        let mut segments = Vec::with_capacity(rects.len());
        let mut segment_widths = Vec::with_capacity(rects.len() / count);
        let mut max_row_end = Some(0u64);
        for column in rects.chunks_exact(count) {
            let mut common_width: Option<u16> = None;
            let mut consistent = true;
            for (&rect, log) in column.iter().zip(spans(capacity)) {
                segments.push((rect, log as usize));
                let width = rect
                    .log_columns
                    .checked_add(rect.log_rows)
                    .and_then(|total| total.checked_sub(log))
                    .and_then(|w| u16::try_from(w).ok());
                match (common_width, width) {
                    (None, Some(w)) => common_width = Some(w),
                    (Some(prev), Some(w)) if prev == w => {}
                    _ => consistent = false,
                }
                if let Some(current_max) = max_row_end {
                    let height = rect.log_rows;
                    let aligned = rect.log_columns <= 8
                        && rect.column & ((1usize << rect.log_columns) - 1) == 0
                        && rect.column + (1usize << rect.log_columns) <= SHEET_COLUMNS
                        && height < u64::BITS
                        && rect.row & ((1u64 << height) - 1) == 0;
                    max_row_end = aligned
                        .then(|| rect.row.checked_add(1u64 << height))
                        .flatten()
                        .map(|end| current_max.max(end));
                }
            }
            segment_widths.push(if consistent {
                common_width.unwrap_or(u16::MAX)
            } else {
                u16::MAX
            });
        }
        let scales = Arc::new(scales);
        Some(Self {
            records: Arc::new(RecordWindows {
                points: RecordPoints::Prefixes(point),
                segments,
                scales: Arc::clone(&scales),
                span_count: count,
                max_row_end,
                segment_widths,
                deferred: None,
            }),
            scales,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.scales.len()
    }

    pub(crate) fn suffix_mass(&self) -> F128 {
        F128::one() + self.scales.iter().copied().sum::<F128>()
    }

    /// Attach the high-coordinate weight as a shared zero-variable scalar table
    /// so every span reuses the column table without cloning or rescaling it.
    pub(crate) fn append(
        &self,
        reads: &mut Vec<TensorRead>,
        segment: usize,
        mut windows: Vec<Window>,
        table: usize,
    ) -> Option<()> {
        let first = segment.checked_mul(self.len())?;
        let width = windows.iter().map(Window::variables).sum::<usize>();
        let target = windows.get_mut(table)?;
        let entries_len = target.table_entries()?.len();
        if self.len() == 1 {
            let &(rect, rank) = self.records.segments.get(first)?;
            let log = self.records.points.get(rank)?.len();
            if rect.log_columns.checked_add(rect.log_rows)? as usize != width + log {
                return None;
            }
            windows.push(self.records.window(first)?);
            reads.push(TensorRead {
                rect,
                windows,
                omitted: Vec::new(),
            });
            return Some(());
        }
        if let Window::Table(values) = target {
            let shared = Arc::new(std::mem::take(values));
            *target = Window::shared_table(&shared, 0..entries_len)?;
        }
        reads.reserve(self.len());
        let insert_at = table + 1;
        for span in 0..self.len() {
            let index = first.checked_add(span)?;
            let &(rect, rank) = self.records.segments.get(index)?;
            let log = self.records.points.get(rank)?.len();
            if rect.log_columns.checked_add(rect.log_rows)? as usize != width + log {
                return None;
            }
            let scale_window = Window::shared_table(&self.scales, span..span + 1)?;
            let record_window = self.records.window(index)?;
            let piece = if span + 1 == self.len() {
                let mut piece = std::mem::take(&mut windows);
                piece.reserve(2);
                piece.insert(insert_at, scale_window);
                piece.push(record_window);
                piece
            } else {
                let mut piece = Vec::with_capacity(windows.len() + 2);
                let (before, after) = windows.split_at_checked(insert_at)?;
                piece.extend(before.iter().cloned());
                piece.push(scale_window);
                piece.extend(after.iter().cloned());
                piece.push(record_window);
                piece
            };
            reads.push(TensorRead {
                rect,
                windows: piece,
                omitted: Vec::new(),
            });
        }
        Some(())
    }

    /// Emits one fused read covering all rank spans of `segment` for the verifier's
    /// terminal plan without cloning or expanding per-span tables.
    pub(crate) fn append_with(
        &self,
        out: &mut Vec<TensorRead>,
        segment: usize,
        windows: Vec<Window>,
        fixed: usize,
        fused: bool,
    ) -> Option<()> {
        if fused {
            self.append_fused(out, segment, windows, fixed)
        } else {
            self.append(out, segment, windows, fixed)
        }
    }

    pub(crate) fn append_fused(
        &self,
        reads: &mut Vec<TensorRead>,
        segment: usize,
        mut windows: Vec<Window>,
        table: usize,
    ) -> Option<()> {
        let width = windows.iter().map(Window::variables).sum::<usize>();
        let _ = windows.get(table)?.table_slice()?;
        let &expected = self.records.segment_widths.get(segment)?;
        if expected == u16::MAX || usize::from(expected) != width {
            return None;
        }
        let first = segment.checked_mul(self.len())?;
        let first_rect = self.records.segments.get(first)?.0;
        windows.push(self.records.fused_window(first)?);
        reads.push(TensorRead {
            rect: first_rect,
            windows,
            omitted: Vec::new(),
        });
        Some(())
    }
}
