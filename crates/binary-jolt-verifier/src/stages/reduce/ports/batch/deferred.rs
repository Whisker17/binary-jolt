//! Direct verifier evaluation of deferred port family claims without
//! materializing intermediate `EndpointField` / `TensorClaim` / `TerminalPlan` graphs.

use super::super::endpoint::{DeferredEnd, EndpointPlan, SegmentWeights};
use super::super::family::{Functional, PortError};
use super::geometry::PortGeometry;
use crate::error::BinaryJoltVerifierError;
use crate::field::{add_product, dot};
use crate::stages::reduce::cycles::family::{
    terminal::{bind_equality, CycleTables, TerminalOutput},
    RecordPieces, TensorClaim, Window,
};
use binary_jolt_arith::family::capacity::spans;
use binary_jolt_arith::{LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;
use std::ops::Range;

fn failure(reason: impl Into<String>) -> BinaryJoltVerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "reduce.cycles".to_owned(),
        reason: reason.into(),
    }
    .into()
}

#[inline]
fn eq_bit(bit: bool, x: F128) -> F128 {
    if bit {
        x
    } else {
        F128::one() + x
    }
}

/// One admitted port family whose endpoint claims are evaluated directly at
/// `reduce.cycles`' terminal instead of compiling per-field `TensorClaim`s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeferredPortFamily {
    geometry: PortGeometry,
    end: DeferredEnd,
    values: Vec<F128>,
    record: Vec<F128>,
    capacity: u64,
    scales: Vec<F128>,
    segment_widths: Vec<u16>,
    max_row_end: u64,
}

impl DeferredPortFamily {
    pub(crate) fn from_deferred(
        geometry: &PortGeometry,
        end: DeferredEnd,
        mut values: Vec<F128>,
        record: Vec<F128>,
    ) -> Result<Self, PortError> {
        let invalid = || PortError::Geometry("a segment read outside its rectangle");
        let groups = &end.0.groups;
        if groups.len() != values.len() || record.len() != geometry.family.records {
            return Err(invalid());
        }
        let capacity = geometry.capacity()?;
        let span_count = capacity.count_ones() as usize;
        if record.len() > usize::BITS as usize
            || capacity
                .checked_sub(1)
                .is_none_or(|m| m.bit_width() as usize != record.len())
            || !geometry.rects.len().is_multiple_of(span_count)
        {
            return Err(invalid());
        }
        let mut scales = Vec::with_capacity(span_count);
        if span_count == 1 {
            scales.push(F128::one());
        } else {
            let mut remaining = record.as_slice();
            let mut prefix = F128::one();
            for log in spans(capacity) {
                let (low, high) = remaining
                    .split_at_checked(log as usize)
                    .ok_or_else(invalid)?;
                let (&bit, zeros) = high.split_first().ok_or_else(invalid)?;
                for &x in zeros {
                    prefix *= F128::one() + x;
                }
                let next = prefix * bit;
                scales.push(prefix + next);
                prefix = next;
                remaining = low;
            }
        }
        let num_segments = geometry.rects.len() / span_count;
        let mut segment_widths = Vec::with_capacity(num_segments);
        let mut max_row_end = 0u64;
        for column in geometry.rects.chunks_exact(span_count) {
            let mut common_width: Option<u16> = None;
            for (&rect, log) in column.iter().zip(spans(capacity)) {
                let width = rect
                    .log_columns
                    .checked_add(rect.log_rows)
                    .and_then(|total| total.checked_sub(log))
                    .and_then(|w| u16::try_from(w).ok())
                    .ok_or_else(invalid)?;
                match common_width {
                    None => common_width = Some(width),
                    Some(prev) if prev == width => {}
                    Some(_) => return Err(invalid()),
                }
                let height = rect.log_rows;
                let aligned = rect.log_columns <= 8
                    && rect.column & ((1usize << rect.log_columns) - 1) == 0
                    && rect.column + (1usize << rect.log_columns) <= SHEET_COLUMNS
                    && height < u64::BITS
                    && rect.row & ((1u64 << height) - 1) == 0;
                if !aligned {
                    return Err(invalid());
                }
                let end_row = rect.row.checked_add(1u64 << height).ok_or_else(invalid)?;
                max_row_end = max_row_end.max(end_row);
            }
            segment_widths.push(common_width.ok_or_else(invalid)?);
        }

        if span_count > 1 {
            let mut zeros: Vec<(usize, usize)> = geometry.stored_zero_columns().collect();
            if !zeros.is_empty() {
                zeros.sort_unstable();
                zeros.dedup();
                let mut zero_mask = 0u64;
                let mut zero_overflow = false;
                for &(seg, _) in &zeros {
                    if seg < u64::BITS as usize {
                        zero_mask |= 1u64 << seg;
                    } else {
                        zero_overflow = true;
                    }
                }
                let suffix = F128::one() + scales.iter().copied().sum::<F128>();
                let family = &geometry.family;
                let reads = &end.0.reads;
                for (group, value) in groups.fields().zip(&mut values) {
                    let key = *group.first;
                    if matches!(key, Functional::Word(_)) {
                        continue;
                    }
                    let mut dead = F128::zero();
                    if let Functional::Flag(flavour) = key {
                        let flag_seg = family.segments.flags.map(|seg| (seg, flavour));
                        if let Some((seg, target_col)) = flag_seg {
                            let hit = zero_overflow
                                || (seg < u64::BITS as usize && (zero_mask >> seg) & 1 != 0);
                            if hit {
                                for &(zseg, col) in &zeros {
                                    if zseg == seg && col == target_col {
                                        dead += F128::one();
                                    }
                                }
                            }
                        }
                    } else {
                        let any_hit = zero_overflow
                            || group.blocks.iter().any(|b| {
                                b.segment < u64::BITS as usize && (zero_mask >> b.segment) & 1 != 0
                            });
                        if any_hit {
                            let aux = reads.read(family, key)?.ok_or_else(invalid)?;
                            let (layout, segments) = family.pointer(key)?;
                            let digit = aux.digit_weights(layout);
                            let storage = aux.weight_storage();
                            for block in group.blocks {
                                if !zero_overflow
                                    && (block.segment >= u64::BITS as usize
                                        || (zero_mask >> block.segment) & 1 == 0)
                                {
                                    continue;
                                }
                                for &(zseg, col) in &zeros {
                                    if zseg != block.segment || col >= block.columns.len() {
                                        continue;
                                    }
                                    if let Some((chunk, weights)) = digit {
                                        if let Some(committed) = segments.chunks.get(chunk) {
                                            let global = block.columns.start + col;
                                            if committed.contains(&global) {
                                                if let Some(&w) =
                                                    weights.get(global - committed.start)
                                                {
                                                    dead += w;
                                                }
                                            }
                                        }
                                    } else {
                                        let global = block.columns.start + col;
                                        if let Some(lcol) = segments.layout_column(layout, global) {
                                            if let Some(&w) = storage.get(lcol) {
                                                dead += w;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !dead.is_zero() {
                        *value = add_product(*value, suffix, dead);
                    }
                }
            }
        }

        Ok(Self {
            geometry: geometry.clone(),
            end,
            values,
            record,
            capacity,
            scales,
            segment_widths,
            max_row_end,
        })
    }

    pub(crate) fn claim_count(&self) -> usize {
        self.values.len()
    }

    pub(crate) fn values(&self) -> &[F128] {
        &self.values
    }

    /// Materializes fused `TensorClaim`s for families that still flow through
    /// `Vec<TensorClaim>` (e.g., straddles or bigint).
    pub(crate) fn materialize_claims(&self) -> Result<Vec<TensorClaim>, PortError> {
        let invalid = || PortError::Geometry("a segment read outside its rectangle");
        let family = &self.geometry.family;
        let reads = &self.end.0.reads;
        let groups = &self.end.0.groups;
        let records = RecordPieces::new(self.capacity, self.record.clone(), &self.geometry.rects)
            .ok_or_else(invalid)?;
        let missing_bits = PortError::Geometry("a bit point of six coordinates");
        let mut claims = Vec::with_capacity(self.values.len());
        for (group, &value) in groups.fields().zip(&self.values) {
            let (pieces, _) = if let Functional::Word(form) = *group.first {
                family.word_reads(
                    form,
                    reads.bits.as_ref().ok_or(missing_bits.clone())?,
                    &reads.lanes,
                )?
            } else {
                family.segment_reads_with(reads, *group.first, group.blocks, true)?
            };
            let mut tensor_reads = Vec::with_capacity(pieces.len());
            for piece in pieces {
                let mut windows =
                    Vec::with_capacity(if matches!(piece.weights, SegmentWeights::Words { .. }) {
                        3
                    } else {
                        2
                    });
                match piece.weights {
                    SegmentWeights::Columns(mut weights) => {
                        weights.resize(weights.len().next_power_of_two(), F128::zero());
                        windows.push(Window::Table(weights));
                    }
                    SegmentWeights::SharedColumns(table) => {
                        windows.push(Window::SharedTable(table));
                    }
                    SegmentWeights::Words { bits, lanes } => {
                        windows
                            .push(Window::shared_table(&bits, 0..bits.len()).ok_or_else(invalid)?);
                        windows.push(
                            Window::shared_table(&lanes, 0..lanes.len()).ok_or_else(invalid)?,
                        );
                    }
                }
                let table = windows.len() - 1;
                records
                    .append_fused(&mut tensor_reads, piece.segment, windows, table)
                    .ok_or_else(invalid)?;
            }
            claims.push(TensorClaim {
                reads: tensor_reads,
                value,
            });
        }
        Ok(claims)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "segment widths, span counts, and block bounds are validated at construction"
    )]
    fn accumulate_segment_weights(
        &self,
        gammas: &[F128],
        seg_weights: &mut Vec<F128>,
        seg_offsets: &mut Vec<(usize, usize)>,
    ) -> Result<(), BinaryJoltVerifierError> {
        let num_segments = self.segment_widths.len();
        seg_offsets.clear();
        seg_offsets.reserve(num_segments);
        let mut total_seg_entries = 0usize;
        for &w in &self.segment_widths {
            let len = 1usize << w;
            seg_offsets.push((total_seg_entries, len));
            total_seg_entries += len;
        }
        seg_weights.clear();
        seg_weights.resize(total_seg_entries, F128::zero());

        let family = &self.geometry.family;
        let reads = &self.end.0.reads;
        let groups: &EndpointPlan = &self.end.0.groups;

        for (group, &gamma) in groups.fields().zip(gammas) {
            if gamma.is_zero() {
                continue;
            }
            let key = *group.first;
            match key {
                Functional::Word(form) => {
                    let bits = reads
                        .bits
                        .as_ref()
                        .ok_or_else(|| failure("word read missing bit weights"))?;
                    let (pieces, _) = family
                        .word_reads(form, bits, &reads.lanes)
                        .map_err(|e| failure(e.to_string()))?;
                    for piece in pieces {
                        let (off, _) = seg_offsets[piece.segment];
                        if let SegmentWeights::Words { bits: b, lanes: l } = piece.weights {
                            let w0 = b.len();
                            for (i, &lw) in l.iter().enumerate() {
                                if !lw.is_zero() {
                                    let gl = gamma * lw;
                                    let start = off + i * w0;
                                    for (dst, &bv) in
                                        seg_weights[start..start + w0].iter_mut().zip(b.iter())
                                    {
                                        *dst = add_product(*dst, gl, bv);
                                    }
                                }
                            }
                        }
                    }
                }
                Functional::Flag(flavour) => {
                    let seg = family
                        .segments
                        .flags
                        .ok_or_else(|| failure("flag functional without flag segment"))?;
                    seg_weights[seg_offsets[seg].0 + flavour] += gamma;
                }
                Functional::Head { .. }
                | Functional::Carry { .. }
                | Functional::Address { .. }
                | Functional::Direct { .. }
                | Functional::Mirror { .. }
                | Functional::Cycle { .. }
                | Functional::Straddle(_)
                | Functional::Padding { .. } => {
                    let aux = reads
                        .read(family, key)
                        .map_err(|e| failure(e.to_string()))?
                        .ok_or_else(|| failure("pointer functional without read"))?;
                    let (layout, segments) =
                        family.pointer(key).map_err(|e| failure(e.to_string()))?;
                    let storage = aux.weight_storage();
                    for block in group.blocks {
                        let (off, len) = seg_offsets[block.segment];
                        let sp = &mut seg_weights[off..off + len];
                        for span in segments.block_columns(layout, block) {
                            let (local, source) = span.map_err(|e| failure(e.to_string()))?;
                            for (d, &w) in sp[local].iter_mut().zip(&storage[source]) {
                                *d = add_product(*d, gamma, w);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::indexing_slicing,
        clippy::too_many_arguments,
        reason = "segment widths, span counts, and block bounds are validated at construction"
    )]
    fn prepare_span(
        &self,
        seg: usize,
        span: usize,
        span_log: usize,
        w: usize,
        log_t: usize,
        cycle: &[F128],
        cycle_tables: &mut CycleTables,
        high_eq_offsets: &mut [usize; LOG_SHEET_COLUMNS + 1],
        scratch: &mut DeferredScratch,
    ) -> Option<PreparedSpan> {
        let span_count = self.scales.len();
        let rect = self.geometry.rects[seg * span_count + span];
        let col_bits = rect.log_columns as usize;
        let height = rect.log_rows as usize;
        let height_in_t = height.min(log_t);
        let row_in_t = (rect.row >> height_in_t) & ((1u64 << (log_t - height_in_t)) - 1);
        let s_base = self.scales[span] * cycle_tables.eval_selector(cycle, height_in_t, row_in_t);
        if s_base.is_zero() {
            return None;
        }
        let p_cols = col_bits.min(w);
        let p_row_end = w - p_cols;
        let p_cycle = 0..p_row_end.min(log_t);
        let p_sheet_end = p_row_end.saturating_sub(log_t);

        let eq_cols = col_bits - p_cols;
        let eq_row_start = p_row_end;
        let eq_row_end = eq_row_start + span_log - eq_cols;
        let eq_cycle = eq_row_start.min(log_t)..eq_row_end.min(log_t);
        let eq_sheet_start = eq_row_start.saturating_sub(log_t);
        let eq_sheet_end = eq_row_end.saturating_sub(log_t);

        let row_key = (eq_cols, eq_cycle.start, eq_cycle.end);
        let row_val = if let Some(&(_, v)) = scratch.row_cache.iter().find(|(k, _)| *k == row_key) {
            v
        } else {
            let mut v = F128::one();
            for (&p, &x) in self.record[eq_cols..eq_cols + eq_cycle.len()]
                .iter()
                .zip(&cycle[eq_cycle.clone()])
            {
                v *= F128::one() + p + x;
            }
            scratch.row_cache.push((row_key, v));
            v
        };
        let s_row = s_base * row_val;
        if s_row.is_zero() {
            return None;
        }
        let high_off = if high_eq_offsets[eq_cols] == usize::MAX {
            let off = scratch.high_eq.len();
            high_eq_offsets[eq_cols] = off;
            scratch
                .high_eq
                .resize(off + (1usize << eq_cols), F128::zero());
            bind_equality(
                &self.record[..eq_cols],
                F128::one(),
                &mut scratch.high_eq[off..],
            );
            off
        } else {
            high_eq_offsets[eq_cols]
        };
        if !p_cycle.is_empty() {
            cycle_tables.ensure(&p_cycle, cycle);
        }
        let log_sheets_rect = height.saturating_sub(log_t);
        let sheet_start = (rect.row >> log_t) as usize;
        Some(PreparedSpan {
            col_start: rect.column,
            col_end: rect.column + (1usize << col_bits),
            p_cols,
            p_cycle,
            p_sheet_end,
            eq_sheet_start,
            eq_sheet_end,
            sheet_point_start: eq_cols + eq_cycle.len(),
            span_log,
            high_range: high_off..high_off + (1usize << eq_cols),
            sheets: sheet_start..sheet_start + (1usize << log_sheets_rect),
            s_row,
        })
    }

    #[expect(
        clippy::indexing_slicing,
        clippy::too_many_arguments,
        reason = "segment widths, span counts, and block bounds are validated at construction"
    )]
    fn evaluate_with_scratch(
        &self,
        gammas: &[F128],
        cycle: &[F128],
        cycle_tables: &mut CycleTables,
        output: &mut TerminalOutput<'_>,
        log_t: usize,
        log_sheets: usize,
        scratch: &mut DeferredScratch,
    ) -> Result<F128, BinaryJoltVerifierError> {
        if cycle.len() != log_t {
            return Err(failure("deferred port cycle point length mismatch"));
        }
        let log_rows = log_t.saturating_add(log_sheets);
        if log_rows >= u64::BITS as usize || self.max_row_end > (1u64 << log_rows) {
            return Err(failure("deferred port rectangle exceeds committed rows"));
        }
        if gammas.len() != self.values.len() {
            return Err(failure("deferred port gamma count mismatch"));
        }

        if matches!(output, TerminalOutput::Weights(_)) {
            return self.evaluate_weights_with_scratch(
                gammas,
                cycle,
                cycle_tables,
                output,
                log_t,
                scratch,
            );
        }

        let span_count = self.scales.len();
        let num_segments = self.segment_widths.len();
        let mut span_logs = [0usize; 64];
        for (slot, log) in span_logs.iter_mut().zip(spans(self.capacity)) {
            *slot = log as usize;
        }

        scratch.seg_offsets.clear();
        scratch.seg_offsets.reserve(num_segments);
        let mut total_seg_entries = 0usize;
        for &w in &self.segment_widths {
            let len = 1usize << w;
            scratch.seg_offsets.push((total_seg_entries, len));
            total_seg_entries += len;
        }
        scratch.seg_weights.clear();
        scratch.seg_weights.resize(total_seg_entries, F128::zero());

        let mut high_eq_offsets = [usize::MAX; LOG_SHEET_COLUMNS + 1];
        scratch.high_eq.clear();
        high_eq_offsets[0] = 0;
        scratch.high_eq.push(F128::one());
        scratch.row_cache.clear();

        for seg in 0..num_segments {
            let w = usize::from(self.segment_widths[seg]);
            let (seg_start, prefix_len) = scratch.seg_offsets[seg];
            for (span, &span_log) in span_logs[..span_count].iter().enumerate() {
                let Some(ps) = self.prepare_span(
                    seg,
                    span,
                    span_log,
                    w,
                    log_t,
                    cycle,
                    cycle_tables,
                    &mut high_eq_offsets,
                    scratch,
                ) else {
                    continue;
                };
                let p_width = 1usize << ps.p_cols;
                let simple_direct = ps.p_cycle.is_empty() && ps.p_sheet_end == 0;
                let col_range = ps.col_start..ps.col_end;
                let high_eq = &scratch.high_eq[ps.high_range.clone()];
                let seg_cols = &mut scratch.seg_weights[seg_start..seg_start + prefix_len];

                for sheet in ps.sheets.clone() {
                    let s = ps.sheet_scale(sheet, &self.record);
                    if s.is_zero() {
                        continue;
                    }
                    let Some((columns, sheet_weight)) = output.block_range(&col_range, sheet)
                    else {
                        continue;
                    };
                    let s = s * sheet_weight;
                    if s.is_zero() {
                        continue;
                    }
                    if simple_direct {
                        accumulate_projected_block(seg_cols, high_eq, columns, p_width, s);
                    } else {
                        let cw = cycle_tables.get(&ps.p_cycle);
                        let p_sheet_v = sheet & ((1usize << ps.p_sheet_end) - 1);
                        let base = p_sheet_v * p_width * cw.len();
                        if high_eq.len() == 1 {
                            for (c, &w_c) in cw.iter().enumerate() {
                                if !w_c.is_zero() {
                                    let sc = s * w_c;
                                    let dst = &mut seg_cols
                                        [base + (c << ps.p_cols)..base + ((c + 1) << ps.p_cols)];
                                    for (d, &v) in dst.iter_mut().zip(columns) {
                                        *d = add_product(*d, sc, v);
                                    }
                                }
                            }
                        } else {
                            scratch.merged.clear();
                            scratch.merged.resize(p_width, F128::zero());
                            accumulate_projected_block(
                                &mut scratch.merged[..p_width],
                                high_eq,
                                columns,
                                p_width,
                                s,
                            );
                            for (c, &w_c) in cw.iter().enumerate() {
                                if !w_c.is_zero() {
                                    let dst = &mut seg_cols
                                        [base + (c << ps.p_cols)..base + ((c + 1) << ps.p_cols)];
                                    for (d, &m) in dst.iter_mut().zip(&scratch.merged[..p_width]) {
                                        *d = add_product(*d, w_c, m);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let family = &self.geometry.family;
        let reads = &self.end.0.reads;
        let groups: &EndpointPlan = &self.end.0.groups;
        let seg_cols_all = &scratch.seg_weights;
        let seg_offsets = &scratch.seg_offsets;
        let mut total = F128::zero();

        for (group, &gamma) in groups.fields().zip(gammas) {
            if gamma.is_zero() {
                continue;
            }
            let key = *group.first;
            let val = match key {
                Functional::Word(form) => {
                    let bits = reads
                        .bits
                        .as_ref()
                        .ok_or_else(|| failure("word read missing bit weights"))?;
                    let mut acc = F128::zero();
                    let lane_weights = reads.lanes.as_slice();
                    let bits_slice = bits.as_slice();
                    for (seg, words) in family
                        .segments
                        .word_pieces(form)
                        .map_err(|e| failure(e.to_string()))?
                    {
                        let (off, _) = seg_offsets[seg.segment];
                        let base_lane = words.start - seg.first_lane;
                        let lw_slice =
                            &lane_weights[words.start - form.first..words.end - form.first];
                        for (i, &lw) in lw_slice.iter().enumerate() {
                            if !lw.is_zero() {
                                let start = off + (base_lane + i) * 64;
                                acc = add_product(
                                    acc,
                                    lw,
                                    dot(bits_slice, &seg_cols_all[start..start + 64]),
                                );
                            }
                        }
                    }
                    acc
                }
                Functional::Flag(flavour) => {
                    let seg = family
                        .segments
                        .flags
                        .ok_or_else(|| failure("flag functional without flag segment"))?;
                    let (off, _) = seg_offsets[seg];
                    seg_cols_all[off + flavour]
                }
                Functional::Head { .. }
                | Functional::Carry { .. }
                | Functional::Address { .. }
                | Functional::Direct { .. }
                | Functional::Mirror { .. }
                | Functional::Cycle { .. }
                | Functional::Straddle(_)
                | Functional::Padding { .. } => {
                    let owned_aux;
                    let aux = if let Some(borrowed) =
                        reads.read_ref(key).map_err(|e| failure(e.to_string()))?
                    {
                        borrowed
                    } else {
                        owned_aux = reads
                            .read(family, key)
                            .map_err(|e| failure(e.to_string()))?
                            .ok_or_else(|| failure("pointer functional without read"))?;
                        owned_aux.as_ref()
                    };
                    let (layout, segments) =
                        family.pointer(key).map_err(|e| failure(e.to_string()))?;
                    let mut acc = F128::zero();
                    if let Some((chunk, weights)) = aux.digit_weights(layout) {
                        let committed = &segments.chunks[chunk];
                        for block in group.blocks {
                            let start = committed.start.max(block.columns.start);
                            let end = committed.end.min(block.columns.end);
                            if start < end {
                                let (off, _) = seg_offsets[block.segment];
                                let lo = off + (start - block.columns.start);
                                let hi = off + (end - block.columns.start);
                                let w_slice =
                                    &weights[start - committed.start..end - committed.start];
                                acc += dot(w_slice, &seg_cols_all[lo..hi]);
                            }
                        }
                    } else {
                        let storage = aux.weight_storage();
                        for block in group.blocks {
                            let (off, len) = seg_offsets[block.segment];
                            let sp = &seg_cols_all[off..off + len];
                            for span in segments.block_columns(layout, block) {
                                let (local, source) = span.map_err(|e| failure(e.to_string()))?;
                                acc += dot(&storage[source], &sp[local]);
                            }
                        }
                    }
                    acc
                }
            };
            total = add_product(total, gamma, val);
        }

        Ok(total)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "segment widths, span counts, and block bounds are validated at construction"
    )]
    fn evaluate_weights_with_scratch(
        &self,
        gammas: &[F128],
        cycle: &[F128],
        cycle_tables: &mut CycleTables,
        output: &mut TerminalOutput<'_>,
        log_t: usize,
        scratch: &mut DeferredScratch,
    ) -> Result<F128, BinaryJoltVerifierError> {
        self.accumulate_segment_weights(
            gammas,
            &mut scratch.seg_weights,
            &mut scratch.seg_offsets,
        )?;
        let span_count = self.scales.len();
        let num_segments = self.segment_widths.len();
        let mut span_logs = [0usize; 64];
        for (slot, log) in span_logs.iter_mut().zip(spans(self.capacity)) {
            *slot = log as usize;
        }
        let mut high_eq_offsets = [usize::MAX; LOG_SHEET_COLUMNS + 1];
        scratch.high_eq.clear();
        high_eq_offsets[0] = 0;
        scratch.high_eq.push(F128::one());
        scratch.row_cache.clear();
        let TerminalOutput::Weights(out_weights) = output else {
            return Ok(F128::zero());
        };
        for seg in 0..num_segments {
            let w = usize::from(self.segment_widths[seg]);
            let (seg_start, prefix_len) = scratch.seg_offsets[seg];
            for (span, &span_log) in span_logs[..span_count].iter().enumerate() {
                let Some(ps) = self.prepare_span(
                    seg,
                    span,
                    span_log,
                    w,
                    log_t,
                    cycle,
                    cycle_tables,
                    &mut high_eq_offsets,
                    scratch,
                ) else {
                    continue;
                };
                let p_width = 1usize << ps.p_cols;
                let simple_direct = ps.p_cycle.is_empty() && ps.p_sheet_end == 0;
                let high_eq = &scratch.high_eq[ps.high_range.clone()];
                let sw = &scratch.seg_weights[seg_start..seg_start + prefix_len];
                for sheet in ps.sheets.clone() {
                    let s = ps.sheet_scale(sheet, &self.record);
                    if s.is_zero() {
                        continue;
                    }
                    let out_start = sheet * SHEET_COLUMNS + ps.col_start;
                    let out_end = sheet * SHEET_COLUMNS + ps.col_end;
                    if let Some(block) = out_weights.get_mut(out_start..out_end) {
                        let src_slice: &[F128] = if simple_direct {
                            sw
                        } else {
                            let cw = cycle_tables.get(&ps.p_cycle);
                            let p_sheet_v = sheet & ((1usize << ps.p_sheet_end) - 1);
                            let base = p_sheet_v * p_width * cw.len();
                            scratch.merged.clear();
                            scratch.merged.resize(p_width, F128::zero());
                            for (c, &w_c) in cw.iter().enumerate() {
                                let src =
                                    &sw[base + (c << ps.p_cols)..base + ((c + 1) << ps.p_cols)];
                                for (m, &v) in scratch.merged.iter_mut().zip(src) {
                                    *m = add_product(*m, w_c, v);
                                }
                            }
                            &scratch.merged[..p_width]
                        };
                        for (hi_idx, &hw) in high_eq.iter().enumerate() {
                            let sh = s * hw;
                            let dst = &mut block[hi_idx * p_width..(hi_idx + 1) * p_width];
                            for (o, &m) in dst.iter_mut().zip(src_slice) {
                                *o = add_product(*o, sh, m);
                            }
                        }
                    }
                }
            }
        }
        Ok(F128::zero())
    }
}

struct PreparedSpan {
    col_start: usize,
    col_end: usize,
    p_cols: usize,
    p_cycle: Range<usize>,
    p_sheet_end: usize,
    eq_sheet_start: usize,
    eq_sheet_end: usize,
    sheet_point_start: usize,
    span_log: usize,
    high_range: Range<usize>,
    sheets: Range<usize>,
    s_row: F128,
}

impl PreparedSpan {
    #[inline]
    #[expect(
        clippy::indexing_slicing,
        reason = "sheet_point_start..span_log is bounded by record length"
    )]
    fn sheet_scale(&self, sheet: usize, record: &[F128]) -> F128 {
        let mut s = self.s_row;
        if self.eq_sheet_start < self.eq_sheet_end {
            for (bit, &p) in record[self.sheet_point_start..self.span_log]
                .iter()
                .enumerate()
            {
                s *= eq_bit(((sheet >> (self.eq_sheet_start + bit)) & 1) != 0, p);
            }
        }
        s
    }
}

#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "dst has length p_width and columns has length high_eq.len() * p_width"
)]
fn accumulate_projected_block(
    dst: &mut [F128],
    high_eq: &[F128],
    columns: &[F128],
    p_width: usize,
    s: F128,
) {
    if high_eq.len() == 1 {
        if p_width == 1 {
            dst[0] = add_product(dst[0], s, columns[0]);
        } else {
            for (d, &c) in dst.iter_mut().zip(columns) {
                *d = add_product(*d, s, c);
            }
        }
        return;
    }
    match p_width {
        1 => {
            dst[0] = add_product(dst[0], s, dot(high_eq, columns));
        }
        2 => {
            let mut a0 = F128::zero();
            let mut a1 = F128::zero();
            for (&hw, blk) in high_eq.iter().zip(columns.as_chunks::<2>().0) {
                a0 = add_product(a0, hw, blk[0]);
                a1 = add_product(a1, hw, blk[1]);
            }
            dst[0] = add_product(dst[0], s, a0);
            dst[1] = add_product(dst[1], s, a1);
        }
        4 => {
            let mut a = [F128::zero(); 4];
            for (&hw, blk) in high_eq.iter().zip(columns.as_chunks::<4>().0) {
                a[0] = add_product(a[0], hw, blk[0]);
                a[1] = add_product(a[1], hw, blk[1]);
                a[2] = add_product(a[2], hw, blk[2]);
                a[3] = add_product(a[3], hw, blk[3]);
            }
            for i in 0..4 {
                dst[i] = add_product(dst[i], s, a[i]);
            }
        }
        8 => {
            let mut a = [F128::zero(); 8];
            for (&hw, blk) in high_eq.iter().zip(columns.as_chunks::<8>().0) {
                for i in 0..8 {
                    a[i] = add_product(a[i], hw, blk[i]);
                }
            }
            for i in 0..8 {
                dst[i] = add_product(dst[i], s, a[i]);
            }
        }
        _ => {
            let mut hi = 0usize;
            while hi + 4 <= high_eq.len() {
                let sh0 = s * high_eq[hi];
                let sh1 = s * high_eq[hi + 1];
                let sh2 = s * high_eq[hi + 2];
                let sh3 = s * high_eq[hi + 3];
                let b0 = &columns[hi * p_width..(hi + 1) * p_width];
                let b1 = &columns[(hi + 1) * p_width..(hi + 2) * p_width];
                let b2 = &columns[(hi + 2) * p_width..(hi + 3) * p_width];
                let b3 = &columns[(hi + 3) * p_width..(hi + 4) * p_width];
                for i in 0..p_width {
                    let mut d = dst[i];
                    d = add_product(d, sh0, b0[i]);
                    d = add_product(d, sh1, b1[i]);
                    d = add_product(d, sh2, b2[i]);
                    d = add_product(d, sh3, b3[i]);
                    dst[i] = d;
                }
                hi += 4;
            }
            if hi + 2 <= high_eq.len() {
                let sh0 = s * high_eq[hi];
                let sh1 = s * high_eq[hi + 1];
                let b0 = &columns[hi * p_width..(hi + 1) * p_width];
                let b1 = &columns[(hi + 1) * p_width..(hi + 2) * p_width];
                for i in 0..p_width {
                    let d = add_product(dst[i], sh0, b0[i]);
                    dst[i] = add_product(d, sh1, b1[i]);
                }
                hi += 2;
            }
            if hi < high_eq.len() {
                let sh = s * high_eq[hi];
                let blk = &columns[hi * p_width..(hi + 1) * p_width];
                for (d, &c) in dst.iter_mut().zip(blk) {
                    *d = add_product(*d, sh, c);
                }
            }
        }
    }
}

#[derive(Default)]
struct DeferredScratch {
    seg_weights: Vec<F128>,
    seg_offsets: Vec<(usize, usize)>,
    high_eq: Vec<F128>,
    row_cache: Vec<((usize, usize, usize), F128)>,
    merged: Vec<F128>,
}

/// Evaluates all deferred port families in one pass with shared `CycleTables` and scratch.
pub(in crate::stages::reduce) fn evaluate_deferred_ports(
    deferred: &[DeferredPortFamily],
    gammas: &[F128],
    cycle: &[F128],
    cycle_tables: &mut CycleTables,
    output: &mut TerminalOutput<'_>,
    log_t: usize,
    log_sheets: usize,
) -> Result<F128, BinaryJoltVerifierError> {
    if cycle.len() != log_t {
        return Err(failure("deferred port cycle point length mismatch"));
    }
    let mut sum = F128::zero();
    let mut offset = 0usize;
    let mut scratch = DeferredScratch::default();
    for fam in deferred {
        let end = offset + fam.claim_count();
        let slice = gammas
            .get(offset..end)
            .ok_or_else(|| failure("deferred port gamma range out of bounds"))?;
        sum += fam.evaluate_with_scratch(
            slice,
            cycle,
            cycle_tables,
            output,
            log_t,
            log_sheets,
            &mut scratch,
        )?;
        offset = end;
    }
    Ok(sum)
}
