use super::SourceSize;
use crate::bitz::bridge::verify::CompactTensorSize;
use crate::bitz::bridge::weights::{term_charge, OmegaTensor, PointSlice};
use crate::bitz::leaves::{LeafSource, LeavesError, Piece, PieceWeight};
use crate::bitz::piop::IntegerLayout;
use crate::points::{eq_index, equality_table};
use binary_jolt_arith::integer::{MOpcode, ViewKind};
use jolt_field::{Field, F128};
use std::{
    ops::Range,
    sync::{Arc, OnceLock},
};

#[cfg(feature = "test-utils")]
pub(in crate::bitz::leaves) fn sources(opcode: MOpcode) -> Vec<LeafSource> {
    read_plan(opcode).sources.clone()
}

fn high_split(layout: &IntegerLayout, width: usize, row_log: usize) -> Result<usize, LeavesError> {
    let low = row_log.saturating_sub(width);
    if row_log > layout.log_bits() || low > 5 || layout.log_slots() > 28 {
        return Err(LeavesError::Weight);
    }
    Ok(low)
}

pub(super) fn sizes(
    layout: &IntegerLayout,
    width: usize,
    row_logs: &[usize],
) -> Result<Vec<SourceSize>, LeavesError> {
    let mut sizes = Vec::new();
    let mut total = 0usize;
    for (index, block) in layout.blocks().iter().enumerate() {
        let opcode = block.opcode().ok_or(LeavesError::Dimension)?;
        let capacity = u32::try_from(layout.capacity(index)).map_err(|_| LeavesError::Dimension)?;
        let height = capacity.checked_ilog2().ok_or(LeavesError::Dimension)? as usize;
        let tiles = term_charge(capacity, 1).map_err(|_| LeavesError::Weight)?;
        let terms = term_charge(capacity, row_logs.len()).map_err(|_| LeavesError::Weight)?;
        for &source in &read_plan(opcode).sources {
            let mut size = SourceSize::empty(source.class(opcode));
            size.terms = terms;
            for &row_log in row_logs {
                let low = high_split(layout, width, row_log)?.min(height);
                let tensor = CompactTensorSize::new(source.bits(), low, height - low)
                    .ok_or(LeavesError::Weight)?;
                // Wide tiles share one table. Shorter tiles have distinct heights,
                // so together they occupy at most one fewer row than that table.
                let word = source.bits().width();
                let tables = tensor.entries + (tensor.entries - word);
                let overhead = tensor.bytes - tensor.entries * size_of::<F128>();
                size.bytes = tiles
                    .checked_mul(overhead)
                    .and_then(|n| n.checked_add(tables * size_of::<F128>()))
                    .and_then(|n| n.checked_add(size.bytes))
                    .ok_or(LeavesError::Weight)?;
            }
            total = total.checked_add(size.bytes).ok_or(LeavesError::Weight)?;
            sizes.push(size);
        }
    }
    if total > 1_805_120 {
        return Err(LeavesError::Weight);
    }
    Ok(sizes)
}

#[derive(PartialEq, Eq)]
struct ContiguousRun {
    a_start: usize,
    table_idx: usize,
    bit_start: usize,
    len: usize,
    overwrite: bool,
}

#[derive(PartialEq, Eq)]
pub(super) struct ReadPlan {
    sources: Vec<LeafSource>,
    runs: Vec<ContiguousRun>,
    dummy: Vec<usize>,
}

/// Both sizing and compilation use the catalogue's first occurrence order.
/// Contiguous copies depend only on the opcode, even when the row log changes.
#[expect(
    clippy::indexing_slicing,
    reason = "MOpcode::ALL and LeafSource::COUNT cover every catalogue slot"
)]
pub(super) fn read_plan(opcode: MOpcode) -> &'static ReadPlan {
    static PLANS: [OnceLock<ReadPlan>; MOpcode::ALL.len()] =
        [const { OnceLock::new() }; MOpcode::ALL.len()];
    PLANS[opcode as usize].get_or_init(|| {
        let mut sources = Vec::with_capacity(LeafSource::COUNT);
        let mut indices = [None; LeafSource::COUNT];
        let mut runs: Vec<ContiguousRun> = Vec::new();
        let mut dummy = Vec::new();
        let class = opcode.class();
        for view in class.views() {
            let mut word = view.kind.value(class.width(), &opcode.dummy());
            while word != 0 {
                dummy.push((view.offset + word.trailing_zeros()) as usize);
                word &= word - 1;
            }
            // Word and quotient views advance both indices together. Signed
            // and gap views can read an extra source or change it at the top bit.
            let width = view.kind.width(class.width());
            let len = match view.kind {
                ViewKind::Word(_) | ViewKind::Quotient => width,
                ViewKind::Flag(_)
                | ViewKind::Complement { .. }
                | ViewKind::Tagged(_)
                | ViewKind::GapWithZero => 1,
            } as usize;
            for bit in (0..width).step_by(len) {
                let a = (view.offset + bit) as usize;
                let Some(read) = view.kind.read(class.width(), bit) else {
                    continue;
                };
                for (source, bit) in LeafSource::reads(read) {
                    let table_idx = *indices[source.slot()].get_or_insert_with(|| {
                        sources.push(source);
                        sources.len() - 1
                    });
                    if let Some(last) = runs.last_mut() {
                        if last.table_idx == table_idx
                            && a == last.a_start + last.len
                            && bit == last.bit_start + last.len
                        {
                            last.len += len;
                            continue;
                        }
                    }
                    runs.push(ContiguousRun {
                        a_start: a,
                        table_idx,
                        bit_start: bit,
                        len,
                        overwrite: false,
                    });
                }
            }
        }
        let mut written = [0u64; LeafSource::COUNT];
        for run in &mut runs {
            let mask = (u64::MAX >> (u64::BITS as usize - run.len)) << run.bit_start;
            let slot = &mut written[run.table_idx];
            run.overwrite = *slot & mask == 0;
            *slot |= mask;
        }
        ReadPlan {
            sources,
            runs,
            dummy,
        }
    })
}

impl ReadPlan {
    pub(super) fn dummy_bits(&self, range: Range<usize>) -> impl Iterator<Item = usize> + '_ {
        self.dummy
            .iter()
            .copied()
            .filter(move |i| range.contains(i))
    }

    // Clip the catalogue runs to a rectangle without revisiting every bit.
    pub(super) fn clipped(
        &self,
        range: Range<usize>,
    ) -> impl Iterator<Item = (LeafSource, usize, usize, usize)> + '_ {
        self.runs.iter().filter_map(move |run| {
            let start = range.start.max(run.a_start);
            let end = range.end.min(run.a_start + run.len);
            if start >= end {
                return None;
            }
            let source = *self.sources.get(run.table_idx)?;
            Some((
                source,
                start - range.start,
                run.bit_start + start - run.a_start,
                end - start,
            ))
        })
    }

    fn tables(
        &self,
        rows: &[F128],
        width: usize,
        first: usize,
        local_low: usize,
        bit_weights: &[F128],
    ) -> Result<Vec<Arc<Vec<F128>>>, LeavesError> {
        let mut tables = self
            .sources
            .iter()
            .map(|source| F128::zeroed_vec(source.bits().width() << local_low))
            .collect::<Vec<_>>();
        let row_log = rows.len().trailing_zeros() as usize;
        let mask = rows.len() - 1;
        for run in &self.runs {
            let table = tables.get_mut(run.table_idx).ok_or(LeavesError::Weight)?;
            let stride = table.len() >> local_low;
            for (u, row) in table.chunks_exact_mut(stride).enumerate() {
                let dst = row
                    .get_mut(run.bit_start..run.bit_start + run.len)
                    .ok_or(LeavesError::Weight)?;
                if row_log < width {
                    for (a, d) in (run.a_start..).zip(dst) {
                        let weight = *bit_weights
                            .get(a >> row_log)
                            .ok_or(LeavesError::Dimension)?;
                        let value = *rows.get(a & mask).ok_or(LeavesError::Dimension)?;
                        *d = crate::field::add_product(*d, value, weight);
                    }
                } else {
                    let start = (((first + u) << width) & mask) + run.a_start;
                    let src = rows
                        .get(start..start + run.len)
                        .ok_or(LeavesError::Dimension)?;
                    if run.overwrite {
                        dst.copy_from_slice(src);
                    } else {
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d += s;
                        }
                    }
                }
            }
        }
        Ok(tables.into_iter().map(Arc::new).collect())
    }
}

pub(super) fn original(
    layout: &IntegerLayout,
    width: usize,
    rows: &[F128],
    columns: &[F128],
    pieces: &mut [Piece],
) -> Result<(), LeavesError> {
    let row_log = rows.len().ilog2() as usize;
    let low = high_split(layout, width, row_log)?;
    let (bit_point, row_point) = columns
        .split_at_checked(width.saturating_sub(row_log))
        .ok_or(LeavesError::Dimension)?;
    let bit_weights = if bit_point.is_empty() {
        Vec::new()
    } else {
        equality_table(bit_point).map_err(|_| LeavesError::Dimension)?
    };
    let mut previous = None;
    for (opcode, _) in layout.m_blocks() {
        let plan = read_plan(opcode);
        let mut piece_indices = Vec::with_capacity(plan.sources.len());
        for &source in &plan.sources {
            let class = source.class(opcode);
            let piece_idx = pieces
                .iter()
                .position(|piece| piece.class == class)
                .ok_or(LeavesError::Weight)?;
            piece_indices.push(piece_idx);
        }
        // Multiply opcodes of the same width read identical catalogue bits.
        let mut full_tables = previous
            .take()
            .filter(|(prior, _)| *prior == plan)
            .map(|(_, tables)| tables);
        for (local_start, tile) in layout
            .shared_record_ranges()
            .filter(|(_, tile)| tile.opcode() == Some(opcode))
        {
            let height = tile.log_capacity;
            let start = usize::try_from(tile.offset).map_err(|_| LeavesError::Dimension)?;
            let local_low = low.min(height);
            let (point, fixed) = row_point
                .split_at_checked(height - local_low)
                .ok_or(LeavesError::Dimension)?;
            let scale =
                eq_index(fixed, start >> height.max(low)).map_err(|_| LeavesError::Dimension)?;
            // Tiles at least as wide as the row table agree on its low coordinates.
            let tile_tables;
            let (tables, row_offset): (&[Arc<Vec<F128>>], usize) = if local_low == low {
                if full_tables.is_none() {
                    full_tables = Some(plan.tables(rows, width, 0, low, &bit_weights)?);
                }
                (full_tables.as_deref().ok_or(LeavesError::Weight)?, 0)
            } else {
                let first = start & ((1 << low) - 1);
                if let Some(full) = &full_tables {
                    (full, first)
                } else {
                    tile_tables = plan.tables(rows, width, first, local_low, &bit_weights)?;
                    (&tile_tables, 0)
                }
            };
            let point = PointSlice::new(point.to_vec());
            for ((&source, table), &piece_idx) in
                plan.sources.iter().zip(tables).zip(&piece_indices)
            {
                let mut tensor = OmegaTensor::on_rows(
                    local_start,
                    point.clone(),
                    source.bits(),
                    Arc::clone(table),
                    row_offset,
                    local_low,
                )
                .map_err(|_| LeavesError::Weight)?;
                tensor.coefficient = scale;
                let piece = pieces.get_mut(piece_idx).ok_or(LeavesError::Weight)?;
                let PieceWeight::Original(weight) = &mut piece.weight else {
                    return Err(LeavesError::Weight);
                };
                weight
                    .push_tensor(tensor)
                    .map_err(|_| LeavesError::Weight)?;
            }
        }
        previous = full_tables.map(|tables| (plan, tables));
    }
    Ok(())
}
