use super::super::LeavesError;
#[cfg(feature = "test-utils")]
use super::super::{BigintLayoutTerms, BigintLeafTerms};
#[cfg(feature = "test-utils")]
use super::BigintChunk;
use super::{bigint_sizes, shared, SourceSize};

#[cfg(feature = "test-utils")]
use crate::bitz::piop::{Block, Rectangle};
use crate::bitz::piop::{ClassKind, IntegerLayout};
#[cfg(feature = "test-utils")]
use crate::bitz::{piop::columns_for_width, plan::Part};
#[cfg(feature = "test-utils")]
use binary_jolt_arith::family::capacity::tile_charge;

pub(super) fn original_sizes(
    layout: &IntegerLayout,
    row_logs: &[usize],
) -> Result<Vec<SourceSize>, LeavesError> {
    if let Some(width) = layout.shared_width() {
        return shared::sizes(layout, width, row_logs);
    }
    let mut out: Vec<SourceSize> = Vec::new();
    let mut rectangle_sources = Vec::new();
    // Every span has the same bit pieces. The first span is widest, so
    // its window count bounds each live tile, including those on rebind.
    for rectangle in layout.rectangles() {
        if layout.rank_start(rectangle.block) != 0 {
            continue;
        }
        let block = layout
            .blocks()
            .get(rectangle.block)
            .ok_or(LeavesError::Dimension)?;
        let ClassKind::M(opcode) = block.kind else {
            continue;
        };
        let capacity =
            u32::try_from(layout.capacity(rectangle.block)).map_err(|_| LeavesError::Dimension)?;
        rectangle_sources.clear();
        let mut seen = 0u16;
        let first = rectangle.first_bit as usize;
        let range = first..first + (1 << rectangle.log_width);
        for (source, ..) in shared::read_plan(opcode).clipped(range) {
            let mask = 1u16 << source.slot();
            if seen & mask == 0 {
                seen |= mask;
                rectangle_sources.push(source);
            }
        }
        for &source in &rectangle_sources {
            let key = source.class(opcode);
            let index = out
                .iter()
                .position(|entry| entry.class == key)
                .unwrap_or(out.len());
            if index == out.len() {
                out.push(SourceSize::empty(key));
            }
            out.get_mut(index)
                .ok_or(LeavesError::Weight)?
                .add_rectangle(rectangle, capacity, source.bits(), row_logs)?;
        }
    }
    for (class, _) in layout.bigint_blocks() {
        let (index, block) = layout
            .blocks()
            .iter()
            .enumerate()
            .find(|(index, block)| block.bigint() == Some(class) && layout.rank_start(*index) == 0)
            .ok_or(LeavesError::Dimension)?;
        let capacity = u32::try_from(layout.capacity(index)).map_err(|_| LeavesError::Dimension)?;
        let rectangles = layout
            .rectangles()
            .iter()
            .filter(|rect| rect.block == index);
        out.extend(bigint_sizes(
            block,
            capacity,
            rectangles,
            row_logs,
            |_, _| {},
        )?);
    }
    Ok(out)
}

#[cfg(feature = "test-utils")]
pub(in crate::bitz::leaves) fn bigint_terms(
    block: &Block,
    capacity: u32,
    row_log: usize,
) -> Result<BigintLeafTerms, LeavesError> {
    let class = block.bigint().ok_or(LeavesError::Dimension)?;
    let bits = class.logical_bits();
    Ok(BigintLeafTerms {
        whole: bigint_layout_terms(block, capacity, [Part::Whole], row_log)?,
        split: bigint_layout_terms(
            block,
            capacity,
            (0..u32::BITS as u8)
                .rev()
                .filter(|&bit| bits & (1 << bit) != 0)
                .map(Part::Bit),
            row_log,
        )?,
    })
}

#[cfg(feature = "test-utils")]
fn bigint_layout_terms(
    block: &Block,
    capacity: u32,
    parts: impl IntoIterator<Item = Part>,
    row_log: usize,
) -> Result<BigintLayoutTerms, LeavesError> {
    let class = block.bigint().ok_or(LeavesError::Dimension)?;
    let rectangles = parts
        .into_iter()
        .map(|part| {
            let (first_bit, log_width) =
                columns_for_width(class.logical_bits(), part).ok_or(LeavesError::Dimension)?;
            Ok(Rectangle {
                block: 0,
                first_bit,
                log_width,
                log_size: log_width + block.log_capacity,
                offset: u64::from(first_bit) << block.log_capacity,
            })
        })
        .collect::<Result<Vec<_>, LeavesError>>()?;
    let mut native: Vec<(_, Vec<_>)> = Vec::new();
    let mut advice = Vec::new();
    let _sizes = bigint_sizes(block, capacity, &rectangles, &[row_log], |chunk, charge| {
        // Each catalogue word has one window on each physical span.
        let terms = charge / tile_charge(capacity) as usize * capacity.count_ones() as usize;
        match chunk {
            BigintChunk::Ram { source, offset } => {
                if let Some((_, offsets)) = native.iter_mut().find(|(group, _)| *group == source) {
                    offsets.push((offset, terms));
                } else {
                    native.push((source, vec![(offset, terms)]));
                }
            }
            BigintChunk::Advice { first_bit, .. } => advice.push((first_bit, terms)),
        }
    })?;
    Ok(BigintLayoutTerms { native, advice })
}
