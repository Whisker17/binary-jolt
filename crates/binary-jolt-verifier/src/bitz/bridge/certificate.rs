//! Original-root reads for the P7 one-hot, mirror and padding relation.

use super::failure;
use super::weights::prefix_mass;
use crate::points::{eq, eq_index, EqualityWindows};

#[path = "bigint_record/terminal.rs"]
mod terminal;
use crate::stages::link::pointer::{
    AuxRead, MirrorCertificate, MirrorCoefficients, PointerFactor, PointerLayout,
};
use crate::stages::link::record::ProductTerm;
use crate::stages::reduce::cycles::family::{
    RecordPieces, RecordWindows, SharedTable, TensorClaim, TensorRead, Window, MAX_TABLE_VARIABLES,
};
use binary_jolt_arith::family::pointer::packed::{RecordRects, RecordSpan};
use binary_jolt_arith::family::pointer::Pointer;
use binary_jolt_arith::integer::placement::RecordPlacement;
use jolt_field::F128;
use jolt_verifier::VerifierError;
use std::{ops::Range, sync::Arc};

/// The P7 one-hot, mirror and padding relation of one affine-digit pointer at
/// a cycle point. The M table's digits and the bigint offsets both certify
/// their committed indicators with it.
#[derive(Clone, Debug)]
pub struct PointerRelation {
    #[cfg(test)]
    layout: PointerLayout,
    factor: PointerFactor,
    mirror: MirrorCertificate,
    indicators: Range<usize>,
}

impl PointerRelation {
    pub fn new(pointer: &Pointer, cycle: &[F128], values: &[F128]) -> Result<Self, VerifierError> {
        let layout =
            PointerLayout::affine_digits(pointer.widths().iter().map(|&width| width as usize))
                .map_err(|error| failure(error.to_string()))?;
        let coefficients = MirrorCoefficients::split(&layout, values)
            .map_err(|error| failure(error.to_string()))?;
        let start = layout.flag_columns().end;
        let mut tables = EqualityWindows::default();
        let factor = PointerFactor::one_slot_with_tables(&layout, cycle, &mut tables)
            .map_err(|error| failure(error.to_string()))?;
        let mirror =
            MirrorCertificate::new_with_tables(&layout, &factor, cycle, coefficients, &mut tables)
                .map_err(|error| failure(error.to_string()))?;
        Ok(Self {
            #[cfg(test)]
            layout,
            factor,
            mirror,
            indicators: start..start + pointer.committed_bits(),
        })
    }

    pub fn read_count(&self) -> usize {
        self.factor.reads().len() + self.mirror.reads().len()
    }

    /// Direct digit reads, then the mirrored and padding reads.
    pub fn reads(&self) -> impl Iterator<Item = &AuxRead> {
        self.factor.reads().iter().chain(self.mirror.reads())
    }

    /// A read's weights on the committed indicator columns.
    pub fn indicator_weights<'a>(&self, read: &'a AuxRead) -> Result<&'a [F128], VerifierError> {
        read.weights()
            .get(self.indicators.clone())
            .ok_or_else(|| failure("pointer certificate has incomplete indicators"))
    }

    /// Terms over the read tables from `first`, with equality at table zero.
    pub fn terms(&self, first: usize, live: usize) -> Vec<ProductTerm> {
        self.mirror.terms(first, &[vec![live]])
    }

    pub fn residual(&self, values: &[F128], live: F128) -> Result<F128, VerifierError> {
        self.mirror
            .residual(values, live)
            .map_err(|error| failure(error.to_string()))
    }
}

/// Direct digits, mirrored digits and the dead-record padding read on the packed M spans.
#[derive(Clone, Debug)]
pub struct PointerCertificate {
    rects: RecordRects,
    live: usize,
    relation: PointerRelation,
    tau: Vec<F128>,
}

impl PointerCertificate {
    pub fn new(
        placement: &RecordPlacement,
        cycle: &[F128],
        tau: Vec<F128>,
        values: &[F128],
    ) -> Result<Self, VerifierError> {
        if placement.log_records().map(|log| log as usize) != Some(tau.len()) {
            return Err(failure(
                "pointer certificate equality point has the wrong dimension",
            ));
        }
        let pointer = placement
            .pointer()
            .ok_or_else(|| failure("missing M pointer"))?;
        let (_, rects) = placement
            .record_rects()
            .ok_or_else(|| failure("missing M rectangles"))?;
        Ok(Self {
            rects,
            live: placement.live() as usize,
            relation: PointerRelation::new(pointer, cycle, values)?,
            tau,
        })
    }

    pub fn spans(&self) -> &[RecordSpan] {
        self.rects.spans()
    }

    pub fn live(&self) -> usize {
        self.live
    }

    pub fn tau(&self) -> &[F128] {
        &self.tau
    }

    pub fn relation(&self) -> &PointerRelation {
        &self.relation
    }

    pub fn planned_read_count(placement: &RecordPlacement) -> usize {
        placement.pointer().map_or(0, Self::reads_for_pointer)
    }

    pub(crate) fn reads_for_pointer(pointer: &Pointer) -> usize {
        MirrorCoefficients::affine_draws(pointer.widths()) + 1
    }

    pub fn read_count(&self) -> usize {
        self.relation.read_count()
    }

    /// Equality at zero, certificate reads next, then the public live prefix.
    pub fn terms(&self) -> Vec<ProductTerm> {
        self.relation.terms(1, self.read_count() + 1)
    }

    pub fn terminal(&self, point: &[F128], values: &[F128]) -> Result<F128, VerifierError> {
        if point.len() != self.tau.len() {
            return Err(failure(
                "pointer certificate endpoint has the wrong dimension",
            ));
        }
        let live = prefix_mass(point, self.live)?;
        let residual = self.relation.residual(values, live)?;
        Ok(eq(&self.tau, point).map_err(|error| failure(error.to_string()))? * residual)
    }

    /// In each span the low `log_width` bits index packed coefficients, even when
    /// they spill across rows. Each read covers the aligned blocks of its digit
    /// or the full indicator range for padding. A fixed-bit selector places each block.
    /// A span of `2^l` reserved ranks from `first` reads the record point's low `l`
    /// coordinates and scales its table by the high ones' equality at `first`;
    /// ranks without a span read zero.
    pub fn claims(
        &self,
        point: &[F128],
        values: &[F128],
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        self.claims_with(point, values, false)
    }

    pub(super) fn claims_with(
        &self,
        point: &[F128],
        values: &[F128],
        fused: bool,
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        if point.len() != self.tau.len() || values.len() != self.read_count() {
            return Err(failure("pointer certificate endpoint shape mismatch"));
        }
        self.linear_claims(
            point,
            fused,
            self.relation.reads().zip(values).map(|(read, &value)| {
                let (first, weights) = read.stored_weights();
                (first, weights, value + read.constant())
            }),
        )
    }

    fn linear_claims<'a>(
        &self,
        point: &[F128],
        fused: bool,
        forms: impl Iterator<Item = (usize, &'a [F128], F128)>,
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        if fused
            && self
                .spans()
                .iter()
                .all(|span| span.log_width as usize <= MAX_TABLE_VARIABLES)
        {
            return self.fused_claims(point, forms);
        }
        let ranks = self.rects.rank_spans().count();
        let mut points = Vec::with_capacity(ranks);
        let mut scales = Vec::with_capacity(ranks);
        for (first, log) in self.rects.rank_spans() {
            let (low, high) = point
                .split_at_checked(log as usize)
                .ok_or_else(|| failure("pointer span exceeds the record point"))?;
            scales.push(
                eq_index(high, (first >> log) as usize)
                    .map_err(|error| failure(error.to_string()))?,
            );
            points.push(low.to_vec());
        }
        // RecordRects repeats the same rank spans for each cell span.
        let records = RecordWindows::new(
            points,
            self.spans()
                .iter()
                .zip((0..ranks).cycle())
                .map(|(span, rank)| (span.rect, rank))
                .collect(),
        );
        forms
            .map(|(first, weights, value)| {
                let indicators = &self.relation.indicators;
                let start = first.saturating_sub(indicators.start);
                let end = (first + weights.len()).min(indicators.end) - indicators.start;
                let reads = self
                    .spans()
                    .iter()
                    .zip(scales.iter().copied().cycle())
                    .enumerate()
                    .flat_map(|(index, (span, scale))| {
                        let offset = span.offset as usize;
                        let local = start.max(offset) - offset
                            ..end
                                .min(offset + (1 << span.log_width))
                                .saturating_sub(offset);
                        aligned_blocks(local).map(move |block| (index, span, scale, block))
                    })
                    .map(|(index, span, scale, (start, log))| {
                        let at = span.offset as usize + start + indicators.start - first;
                        let record = records
                            .window(index)
                            .ok_or_else(|| failure("pointer span has no record window"))?;
                        let table = weights
                            .get(at..at + (1 << log))
                            .ok_or_else(|| failure("pointer read block leaves its indicators"))?
                            .iter()
                            .map(|&weight| scale * weight)
                            .collect();
                        let fixed = (log..span.log_width)
                            .map(|bit| F128::from_raw(u128::from((start >> bit) & 1 != 0)))
                            .collect();
                        Ok(TensorRead {
                            rect: span.rect,
                            windows: vec![Window::Table(table), Window::Eq(fixed), record],
                            omitted: Vec::new(),
                        })
                    })
                    .collect::<Result<_, VerifierError>>()?;
                Ok(TensorClaim { reads, value })
            })
            .collect()
    }

    // A cell span has the same indicator weights across all its rank spans.
    // RecordPieces applies the high rank selector once per span. Zeros outside
    // the stored digit interval replace the aligned blocks of the expanded read.
    fn fused_claims<'a>(
        &self,
        point: &[F128],
        forms: impl Iterator<Item = (usize, &'a [F128], F128)>,
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        let rects: Vec<_> = self.spans().iter().map(|s| s.rect).collect();
        let invalid = || failure("invalid packed pointer span");
        let pieces =
            RecordPieces::new(self.rects.ranks(), point.to_vec(), &rects).ok_or_else(invalid)?;
        let indicators = &self.relation.indicators;
        forms
            .map(|(first, weights, value)| {
                let mut reads = Vec::new();
                let weights = Arc::new(weights.to_vec());
                for (segment, span) in self.spans().iter().step_by(pieces.len()).enumerate() {
                    let width = 1usize << span.log_width;
                    let base = indicators.start + span.offset as usize;
                    let start = first.max(base);
                    let end = (first + weights.len())
                        .min(base + width)
                        .min(indicators.end);
                    if start >= end {
                        continue;
                    }
                    let table = SharedTable::padded(
                        &weights,
                        start - first..end - first,
                        start - base,
                        width,
                    )
                    .ok_or_else(invalid)?;
                    let mut windows = Vec::with_capacity(2);
                    windows.push(Window::SharedTable(table));
                    pieces
                        .append_fused(&mut reads, segment, windows, 0)
                        .ok_or_else(invalid)?;
                }
                Ok(TensorClaim { reads, value })
            })
            .collect()
    }
}

/// The largest aligned power-of-two blocks covering `range`, low first.
fn aligned_blocks(range: Range<usize>) -> impl Iterator<Item = (usize, u32)> {
    let end = range.end;
    std::iter::successors(
        Some(range.start).filter(|&start| start < end),
        move |&start| Some(start + (1 << block_log(start, end))).filter(|&next| next < end),
    )
    .map(move |start| (start, block_log(start, end)))
}

fn block_log(start: usize, end: usize) -> u32 {
    let aligned = if start == 0 {
        usize::BITS - 1
    } else {
        start.trailing_zeros()
    };
    aligned.min((end - start).ilog2())
}

#[cfg(test)]
mod tests;
