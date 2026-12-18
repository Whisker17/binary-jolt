//! A straddle family's port geometry from its record segments.

use super::super::direction::{FamilyLowering, WordSource};
use super::super::family::{
    PointerSegment, PointerSegments, PortError, PortFamily, PortSegments, Selector, TileTable,
    WordSegment,
};
use crate::stages::link::pointer::PointerLayout;
use binary_jolt_arith::straddle::{Family, Segment};
use binary_jolt_arith::Layout;

/// The family over `2^records` records with affine `cycle` and `base`
/// pointers, segments numbered in [`Family::segments`] order, each digit's
/// nonzero indicators packed into descending power-of-two blocks. Its RAM
/// frame starts at address zero, since the link reads the relative byte
/// address `8A + o`.
pub fn straddle_family(
    family: Family,
    records: usize,
    cycle: PointerLayout,
    base: PointerLayout,
    ram: &Layout,
    tiles: TileTable,
) -> Result<PortFamily, PortError> {
    if !cycle.is_affine() || !base.is_affine() {
        return Err(PortError::Geometry("straddle pointers are affine"));
    }
    let widths = |layout: &PointerLayout| {
        (layout.chunks().iter())
            .map(|chunk| u8::try_from(chunk.bits.len()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| PortError::Geometry("a digit wider than a byte"))
    };
    let (cycle_widths, base_widths) = (widths(&cycle)?, widths(&base)?);
    let mut words = Vec::new();
    let mut blocks = [Vec::new(), Vec::new()];
    // The next unpacked committed column of each digit, cycle then base.
    let mut next: [Vec<usize>; 2] = [&cycle, &base].map(|layout| {
        layout
            .chunks()
            .iter()
            .map(|chunk| chunk.columns.start)
            .collect()
    });
    for (index, segment) in family.segments(&cycle_widths, &base_widths).enumerate() {
        match segment {
            Segment::Delta => words.push((
                WordSource::Delta(0),
                WordSegment {
                    segment: index,
                    first_lane: 0,
                    lane_bits: 1,
                },
            )),
            Segment::Pointer { digit, log_block } | Segment::Base { digit, log_block } => {
                let pointer = usize::from(matches!(segment, Segment::Base { .. }));
                let start = (next.get_mut(pointer).and_then(|next| next.get_mut(digit)))
                    .ok_or(PortError::Geometry("a block outside the pointer's digits"))?;
                let end = (1_usize.checked_shl(u32::from(log_block)))
                    .and_then(|size| start.checked_add(size))
                    .ok_or(PortError::Geometry("a pointer block overflows"))?;
                blocks
                    .get_mut(pointer)
                    .ok_or(PortError::Geometry("a pointer"))?
                    .push(PointerSegment {
                        segment: index,
                        columns: *start..end,
                    });
                *start = end;
            }
        }
    }
    let [cycle_blocks, base_blocks] = blocks;
    let segments = |layout: &PointerLayout, blocks| PointerSegments {
        chunks: layout
            .chunks()
            .iter()
            .map(|chunk| chunk.columns.clone())
            .collect(),
        blocks,
    };
    let segments = PortSegments {
        words,
        flags: None,
        cycle: segments(&cycle, cycle_blocks),
        bases: vec![segments(&base, base_blocks)],
    };
    let relative = Layout::new_with_configuration(
        ram.log_K_bytecode(),
        ram.log_K_ram(),
        0,
        ram.configuration(),
    )
    .map_err(|_| PortError::Geometry("the relative RAM frame"))?;
    PortFamily::new(
        FamilyLowering::straddle(family),
        records,
        Selector::Tiles(tiles),
        cycle,
        vec![base],
        relative,
        segments,
    )
}
