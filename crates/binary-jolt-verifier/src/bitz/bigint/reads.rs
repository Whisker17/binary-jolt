//! Original-root openings for the fixture's quotient and slack.

use super::BigintPlacement;
use binary_jolt_arith::family::{capacity::ranges, segments::Rect};
use jolt_field::F128;
use std::sync::Arc;

use crate::bitz::bridge::weights::{OmegaTensor, TableBits};
use crate::bitz::leaves::{AdviceKind, LeafSchedule, LeavesError, NormalizedLeaves, PieceClass};
use crate::bitz::piop::IntegerLayout;
use crate::bitz::plan::IntegerClass;
use crate::points::eq_index;
use crate::stages::reduce::cycles::family::{TensorClaim, TensorRead, Window, MAX_TABLE_VARIABLES};

/// Each placement entry records the first logical bit of a dyadic committed region.
/// The low local coordinates index its bits, and the high coordinates index its records.
pub fn advice_claims(
    layout: &IntegerLayout,
    normalized: &NormalizedLeaves,
    placement: &BigintPlacement,
) -> Result<Vec<TensorClaim>, LeavesError> {
    advice_claims_with_plan(layout, normalized, placement, None)
}

#[derive(Debug)]
pub(crate) struct AdvicePlan(Vec<(AdviceKind, Vec<ReadGeometry>)>);

impl AdvicePlan {
    pub(crate) fn compile(
        layout: &IntegerLayout,
        schedule: &LeafSchedule,
        placement: &BigintPlacement,
    ) -> Result<Self, LeavesError> {
        let mut entries = Vec::new();
        for class in &schedule.combined_classes {
            if let PieceClass::BigintAdvice {
                ordinal,
                first_bit,
                bits,
            } = *class
            {
                let kind = AdviceKind::Bigint {
                    ordinal,
                    first_bit,
                    bits,
                };
                let geometry = geometry(layout, placement, ordinal, first_bit, bits)?;
                entries.push((kind, geometry));
            }
        }
        Ok(Self(entries))
    }
}

fn geometry(
    layout: &IntegerLayout,
    placement: &BigintPlacement,
    ordinal: usize,
    first_bit: u32,
    bits: TableBits,
) -> Result<Vec<ReadGeometry>, LeavesError> {
    let kind = *IntegerClass::BIGINT
        .get(ordinal)
        .ok_or(LeavesError::Dimension)?;
    let capacity = layout.class_capacity(kind);
    let class = placement
        .classes()
        .iter()
        .find(|class| class.ordinal() == ordinal)
        .ok_or(LeavesError::Dimension)?;
    let n = capacity.count_ones() as usize;
    if n == 0
        || !class.rects().len().is_multiple_of(n)
        || class
            .pointer()
            .is_some_and(|p| p.capacity() != u64::from(capacity))
    {
        return Err(LeavesError::Dimension);
    }
    let group = class
        .rects()
        .chunks_exact(n)
        .rev()
        .find(|rects| rects.first().is_some_and(|(start, _)| *start <= first_bit))
        .ok_or(LeavesError::Dimension)?;
    ranges(u64::from(capacity))
        .zip(group)
        .map(|((first, log), rect)| {
            let mut geometry =
                ReadGeometry::new(first_bit, bits, std::slice::from_ref(rect), log as usize)?;
            geometry.first_rank = first as usize;
            Ok(geometry)
        })
        .collect()
}

pub(crate) fn advice_claims_with_plan(
    layout: &IntegerLayout,
    normalized: &NormalizedLeaves,
    placement: &BigintPlacement,
    plan: Option<&AdvicePlan>,
) -> Result<Vec<TensorClaim>, LeavesError> {
    normalized
        .advice
        .iter()
        .filter_map(|endpoint| match endpoint.kind {
            AdviceKind::Bigint {
                ordinal,
                first_bit,
                bits,
            } => Some((ordinal, first_bit, bits, endpoint)),
            AdviceKind::M(_) => None,
        })
        .map(|(ordinal, first_bit, bits, endpoint)| {
            let (_, block) = layout
                .bigint_blocks()
                .find(|(class, _)| class.ordinal() == ordinal)
                .ok_or(LeavesError::Dimension)?;
            let local;
            let spans = if let Some(plan) = plan {
                plan.0
                    .iter()
                    .find(|(kind, _)| *kind == endpoint.kind)
                    .map(|(_, geometry)| geometry)
                    .ok_or(LeavesError::Dimension)?
            } else {
                local = geometry(layout, placement, ordinal, first_bit, bits)?;
                &local
            };
            let mut reads = Vec::with_capacity(endpoint.omega.term_count());
            for tensor in endpoint.omega.table_tensors() {
                if tensor.bits() != bits || !tensor.fits(block.log_capacity) {
                    return Err(LeavesError::Weight);
                }
                let index = spans.partition_point(|span| span.first_rank <= tensor.start());
                let geometry = spans
                    .get(index.checked_sub(1).ok_or(LeavesError::Dimension)?)
                    .ok_or(LeavesError::Dimension)?;
                if tensor.start() - geometry.first_rank + (1 << tensor.local_log())
                    > 1 << geometry.log_capacity
                {
                    return Err(LeavesError::Weight);
                }
                geometry.append_reads(tensor, block.records as usize, &mut reads)?;
            }
            if reads.is_empty() {
                if block.records != 0 || endpoint.value != F128::default() {
                    return Err(LeavesError::Weight);
                }
                let rect = spans.first().ok_or(LeavesError::Dimension)?.rect;
                reads.push(TensorRead {
                    rect,
                    windows: vec![
                        Window::Table(vec![F128::default()]),
                        Window::vertex(0, (rect.log_columns + rect.log_rows) as usize)
                            .ok_or(LeavesError::Dimension)?,
                    ],
                    omitted: Vec::new(),
                });
            }
            Ok(TensorClaim {
                reads,
                value: endpoint.value,
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct ReadGeometry {
    first_rank: usize,
    rect: Rect,
    width: usize,
    fixed_log: usize,
    fixed_index: usize,
    log_capacity: usize,
}

impl ReadGeometry {
    fn new(
        endpoint_first_bit: u32,
        bits: TableBits,
        rects: &[(u32, Rect)],
        log_capacity: usize,
    ) -> Result<Self, LeavesError> {
        let width = bits.width();
        let piece_log = width.ilog2() as usize;
        rects
            .iter()
            .find_map(|&(first_bit, mut rect)| {
                let offset = endpoint_first_bit.checked_sub(first_bit)? as usize;
                let region_log =
                    ((rect.log_columns + rect.log_rows) as usize).checked_sub(log_capacity)?;
                let region_width = 1usize.checked_shl(region_log as u32)?;
                let remaining_bits = region_log.checked_sub(piece_log)?;
                if !offset.is_multiple_of(width) || offset.checked_add(width)? > region_width {
                    return None;
                }
                // Fix any in-sheet column coordinates in the rectangle itself.
                // Fixed row coordinates below the record bits select the advice region.
                let column_log = rect.log_columns as usize;
                let removed = if column_log <= region_log {
                    column_log.saturating_sub(piece_log)
                } else {
                    0
                };
                let removed_mask = ((1usize << removed) - 1) << piece_log;
                rect.column += offset & removed_mask;
                rect.log_columns -= removed as u32;
                Some(Self {
                    first_rank: 0,
                    rect,
                    width,
                    fixed_log: remaining_bits - removed,
                    fixed_index: offset >> (piece_log + removed),
                    log_capacity,
                })
            })
            .ok_or(LeavesError::Dimension)
    }

    fn append_reads(
        &self,
        tensor: &OmegaTensor,
        live: usize,
        reads: &mut Vec<TensorRead>,
    ) -> Result<(), LeavesError> {
        let max_low_log = MAX_TABLE_VARIABLES
            .checked_sub(self.width.ilog2() as usize)
            .ok_or(LeavesError::Weight)?;
        let tensor_log = tensor.low_log() + tensor.point().len();
        let mut start = tensor.start();
        let end = live.min(start + (1usize << tensor_log));
        while start < end {
            // The largest aligned window that stays in the live prefix.
            let log = (end - start).ilog2().min(start.trailing_zeros()) as usize;
            let log = if tensor.low_log() > max_low_log {
                log.min(max_low_log)
            } else {
                log
            };
            let local = start - tensor.start();
            let low_log = log.min(tensor.low_log());
            let low_start = local & (tensor.low_records() - 1);
            let free = log.saturating_sub(tensor.low_log());
            let (point, fixed) = tensor
                .point()
                .split_at_checked(free)
                .ok_or(LeavesError::Dimension)?;
            let coefficient = if fixed.is_empty() {
                tensor.coefficient
            } else {
                tensor.coefficient
                    * eq_index(fixed, local >> (tensor.low_log() + free))
                        .map_err(|_| LeavesError::Dimension)?
            };
            // A fixed row digit separates the advice bits from the record
            // coordinates. Sum the low-record slices with their selectors.
            let table_log = if self.fixed_log == 0 { low_log } else { 0 };
            let table_rows = 1 << table_log;
            let fixed_bits = self.fixed_log + low_log - table_log;
            let count = 1 << (low_log - table_log);
            let shared = tensor
                .point_owner(free)
                .map(Arc::clone)
                .or_else(|| (count > 1 && !point.is_empty()).then(|| Arc::new(point.to_vec())));
            reads.reserve(count);
            for index in 0..count {
                let first = self.width * (low_start + index * table_rows);
                let (owner, offset) = tensor.table_owner();
                let first = offset + first;
                let table = Window::shared_table(owner, first..first + self.width * table_rows)
                    .ok_or(LeavesError::Dimension)?;
                let fixed_index = self.fixed_index | (index << self.fixed_log);
                let mut windows = Vec::with_capacity(5);
                windows.push(table);
                windows.push(Window::Table(vec![coefficient]));
                if fixed_bits != 0 {
                    windows.push(
                        Window::vertex(fixed_index, fixed_bits).ok_or(LeavesError::Dimension)?,
                    );
                }
                if let Some(owner) = &shared {
                    windows.push(Window::SharedEq(Arc::clone(owner)));
                } else if !point.is_empty() {
                    windows.push(Window::Eq(point.to_vec()));
                }
                if log < self.log_capacity {
                    let high = (start - self.first_rank) >> log;
                    windows.push(
                        Window::vertex(high, self.log_capacity - log)
                            .ok_or(LeavesError::Dimension)?,
                    );
                }
                reads.push(TensorRead {
                    rect: self.rect,
                    windows,
                    omitted: Vec::new(),
                });
            }
            start += 1usize << log;
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the test constructs valid tensor shapes"
)]
mod tests {
    use super::{OmegaTensor, ReadGeometry, Rect, F128};
    use crate::bitz::bridge::weights::TableBits;
    use jolt_field::Zero;

    // keep: (c) Spilled advice words use each span's local ranks after rebinding.
    #[test]
    #[expect(clippy::indexing_slicing, reason = "fixed thirteen-rank fixture")]
    fn advice_spans_match_the_live_prefix() {
        use super::{
            advice_claims, eq_index, ranges, AdviceKind, BigintPlacement, IntegerLayout,
            NormalizedLeaves,
        };
        use crate::bitz::bigint::BigintClassPlacement;
        use crate::bitz::bridge::weights::Omega;
        use crate::bitz::leaves::AdviceEndpoint;

        let mut layout = IntegerLayout::new_bigint(13).unwrap();
        let point = [3, 5, 7, 11].map(F128::from_raw);
        let mut rects = Vec::new();
        let mut terms = Vec::new();
        for (first, log) in ranges(13) {
            let (low, high) = point.split_at(log as usize);
            terms.push(
                OmegaTensor::packed_word_window(first as usize, low.to_vec())
                    .unwrap()
                    .scaled(eq_index(high, (first >> log) as usize).unwrap()),
            );
            rects.push((
                768,
                Rect {
                    column: 0,
                    row: first * 8,
                    log_columns: 6,
                    log_rows: log + 3,
                },
            ));
        }
        let leaves = NormalizedLeaves {
            advice: vec![AdviceEndpoint {
                kind: AdviceKind::Bigint {
                    ordinal: 0,
                    first_bit: 768 + 3 * 64,
                    bits: TableBits::Word,
                },
                omega: Omega::tensors(terms).unwrap(),
                value: F128::zero(),
            }],
            ..Default::default()
        };
        for live in [13, 9, 3, 0, 12] {
            let mut counts = [0; 10];
            counts[0] = live;
            layout
                .bind_bigint_counts(&Default::default(), &counts)
                .unwrap();
            let placement = BigintPlacement {
                counts,
                classes: vec![BigintClassPlacement {
                    ordinal: 0,
                    live,
                    rects: rects.clone(),
                    pointer: None,
                    ports: None,
                }],
            };
            let claims = advice_claims(&layout, &leaves, &placement).unwrap();
            assert_eq!(claims.len(), 1);
            let reads = &claims[0].reads;
            for read in reads {
                read.check(7).unwrap();
            }
            for row in 0..13 * 8 {
                for bit in [0, 1, 63] {
                    let expected = if row % 8 == 3 && row / 8 < live {
                        eq_index(&point, (row / 8) as usize).unwrap() * F128::from_raw(1 << bit)
                    } else {
                        F128::zero()
                    };
                    assert_eq!(
                        reads
                            .iter()
                            .map(|read| read.lifted_at_cell(bit, row))
                            .sum::<F128>(),
                        expected,
                        "live={live} row={row} bit={bit}"
                    );
                }
            }
        }
    }

    // keep: (c) Padded advice reads agree with the dense extension
    #[test]
    fn bigint_advice_reads_match_the_padded_table() {
        let geometry = ReadGeometry {
            first_rank: 0,
            rect: Rect {
                column: 64,
                row: 256,
                log_columns: 6,
                log_rows: 8,
            },
            width: 64,
            fixed_log: 3,
            fixed_index: 5,
            log_capacity: 5,
        };
        let point = F128::from_raw(19);
        let mut tensor = OmegaTensor::new(
            8,
            vec![point],
            TableBits::Word,
            (1..=256).map(F128::from_raw).collect(),
        )
        .unwrap();
        for (live, coefficient) in [(15, 37), (16, 37), (16, 1)] {
            tensor.coefficient = F128::from_raw(coefficient);
            let mut reads = Vec::new();
            geometry.append_reads(&tensor, live, &mut reads).unwrap();
            for read in &reads {
                read.check(9).unwrap();
            }
            for row in 0..256 {
                let record = row >> 3;
                for column in 0..64 {
                    let expected = if row & 7 == 5 && (8..live).contains(&record) {
                        let local = record - 8;
                        let high = if local < 4 {
                            F128::from_raw(1) + point
                        } else {
                            point
                        };
                        let value = F128::from_raw((64 * (local % 4) + column + 1) as u128);
                        tensor.coefficient * high * value
                    } else {
                        F128::zero()
                    };
                    let actual = reads
                        .iter()
                        .map(|read| read.lifted_at_cell(64 + column, 256 + row as u64))
                        .sum::<F128>();
                    assert_eq!(actual, expected, "live={live}, row={row}, column={column}");
                }
            }
        }
    }
}
