//! Binary pointer and coverage checks, plus the Xgf128 high write.

use super::{
    error, BinaryRead, BinaryRecordShape, MirrorCertificate, MirrorCoefficients, PointerFactor,
};
use crate::bitz::bridge::records::RecordRelation;
use crate::bitz::bridge::weights::{prefix_mass, Omega};
use crate::points;
use crate::stages::hosted::HostedMember;
use crate::stages::link::record::{evaluate_products, ProductTerm};
use crate::stages::reduce::cycles::family::{TensorClaim, TensorRead, Window};
use binary_jolt_arith::family::capacity::{ranges, RecordEntries, RecordType};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::FamilyKind;
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;

impl BinaryRecordShape {
    pub fn gf_degree(&self) -> Result<usize, VerifierError> {
        Ok(RecordRelation::new(self.pointer.chunks().len())?.masked_degree())
    }
}

pub(super) fn packed_read() -> BinaryRead {
    BinaryRead {
        group: 0,
        weights: (64..128).map(|bit| F128::from_raw(1u128 << bit)).collect(),
        constant: F128::zero(),
    }
}

/// The contribution of the complementary word to the packed Zbc product.
pub fn pack_h(class: RecordType, h: u64) -> Result<F128, VerifierError> {
    let RecordType::CarrylessMultiply(instruction) = class else {
        return Err(error("expected a Zbc class"));
    };
    Ok(F128::from_raw(match instruction {
        0 => u128::from(h) << 64,
        1 => u128::from(h),
        2 => u128::from(h & (u64::MAX >> 1)),
        _ => return Err(error("invalid Zbc class")),
    }))
}

/// Xgf128 opens the full high increment. Each live Zbc tile contributes one
/// restriction of the endpoint equality polynomial and its own packing weights.
pub fn packed_claim(
    shape: &BinaryRecordShape,
    rects: &[Rect],
    point: &[F128],
    high: F128,
    records: &RecordEntries,
) -> Result<TensorClaim, VerifierError> {
    if shape.is_gf() {
        return shape
            .read_claims(rects, point, vec![packed_read()], &[high], false)?
            .pop()
            .ok_or_else(|| error("missing Xgf128 high claim"));
    }
    let capacity = shape.physical_capacity(rects)?;
    let tiles = records
        .class_tiles(FamilyKind::CarrylessMultiply)
        .map_err(error)?;
    let invalid = || error("invalid Zbc tile geometry");
    if point.len() != shape.records() || tiles.live() > capacity {
        return Err(invalid());
    }
    if tiles.live() == 0 {
        if !high.is_zero() {
            return Err(error("nonzero Zbc claim on an empty family"));
        }
        let mut zero = packed_read();
        zero.weights.fill(F128::zero());
        return shape
            .read_claims(rects, point, vec![zero], &[high], false)?
            .pop()
            .ok_or_else(invalid);
    }
    let mut reads = Vec::with_capacity(tiles.tiles().len());
    // The first segment begins with the word in both natural and compact layouts.
    // Dyadic alignment puts each live tile entirely inside a single capacity span.
    let mut spans = ranges(capacity).zip(rects).peekable();
    for tile in tiles.tiles() {
        while spans
            .peek()
            .is_some_and(|((first, log), _)| tile.global_start >= first + (1u64 << log))
        {
            let _ = spans.next();
        }
        let &((first, log), &rect) = spans.peek().ok_or_else(invalid)?;
        let _ = rect.checked_end().ok_or_else(invalid)?;
        let width = rect
            .log_columns
            .checked_add(rect.log_rows)
            .and_then(|bits| bits.checked_sub(log + 6))
            .ok_or_else(invalid)?;
        let (low, high) = point
            .split_at_checked(tile.log_size as usize)
            .ok_or_else(invalid)?;
        let scale =
            points::eq_index(high, (tile.global_start >> tile.log_size) as usize).map_err(error)?;
        let weights = (0..64)
            .map(|bit| Ok(scale * pack_h(tile.class_id, 1u64 << bit)?))
            .collect::<Result<Vec<_>, VerifierError>>()?;
        let mut windows = vec![Window::Table(weights)];
        if width != 0 {
            windows.push(Window::vertex(0, width as usize).ok_or_else(invalid)?);
        }
        windows.push(Window::Eq(low.to_vec()));
        if tile.log_size > log || log + 6 + width >= u64::BITS {
            return Err(invalid());
        }
        let variables = 6 + width + tile.log_size;
        let start = (tile.global_start - first)
            .checked_shl(6 + width)
            .ok_or_else(invalid)?;
        let (column, row) = rect.cell(start);
        let log_columns = rect.log_columns.min(variables);
        reads.push(TensorRead {
            rect: Rect {
                column,
                row,
                log_columns,
                log_rows: variables - log_columns,
            },
            windows,
            omitted: Vec::new(),
        });
    }
    Ok(TensorClaim { reads, value: high })
}

pub(super) fn reads(
    shape: &BinaryRecordShape,
    (r_bit, r_3, r_5): (&[F128], &[F128], &[F128]),
    coefficients: Vec<MirrorCoefficients>,
) -> Result<(Vec<BinaryRead>, MirrorCertificate), VerifierError> {
    if r_bit.len() != 6 {
        return Err(error("invalid binary read geometry"));
    }
    let pointer = shape.pointer();
    let direct = PointerFactor::one_slot(pointer, r_3).map_err(error)?;
    let certificate = MirrorCertificate::new(pointer, &direct, r_3, coefficients).map_err(error)?;
    let write = shape
        .is_gf()
        .then(|| PointerFactor::one_slot(pointer, r_5))
        .transpose()
        .map_err(error)?;
    let mut reads = direct
        .reads()
        .iter()
        .chain(certificate.reads())
        .chain(write.iter().flat_map(|factor| factor.reads()))
        .map(|read| BinaryRead {
            group: BinaryRecordShape::AUX_GROUP,
            weights: read.weights().to_vec(),
            constant: read.constant(),
        })
        .collect::<Vec<_>>();
    if shape.is_gf() {
        reads.push(BinaryRead {
            group: 0,
            weights: points::equality_table(r_bit).map_err(error)?,
            constant: F128::zero(),
        });
    }
    Ok((reads, certificate))
}

/// The equality factor, live mask and masked gather weight are public. The
/// prover opens only the pointer reads and any Xgf128 IncHi at the record endpoint.
#[derive(Clone, Debug)]
pub struct RecordReduction {
    shape: BinaryRecordShape,
    rects: Vec<Rect>,
    live: usize,
    r_bit: Vec<F128>,
    omega: Omega,
    coverage: F128,
    input: F128,
    tau: Vec<F128>,
    degrees: Vec<usize>,
    reads: Vec<BinaryRead>,
    terms: Vec<ProductTerm>,
}

impl RecordReduction {
    pub const PUBLIC: usize = 3;

    #[expect(
        clippy::too_many_arguments,
        reason = "the two cycle points and transcript draws are fixed by different stages"
    )]
    pub fn new(
        shape: BinaryRecordShape,
        rects: Vec<Rect>,
        live: usize,
        points: (&[F128], &[F128], &[F128]),
        (omega, coverage, write): (Omega, F128, F128),
        input: F128,
        tau: Vec<F128>,
        mirror: &[F128],
    ) -> Result<Self, VerifierError> {
        if tau.len() != shape.records() || live as u64 > shape.physical_capacity(&rects)? {
            return Err(error("invalid binary record domain"));
        }
        let coefficients = MirrorCoefficients::split(shape.pointer(), mirror).map_err(error)?;
        let (reads, certificate) = reads(&shape, points, coefficients)?;
        let degrees = vec![shape.gf_degree()?; shape.records()];
        let start = Self::PUBLIC;
        let direct_end = start + certificate.factor_reads();
        let write_start = direct_end + certificate.reads().len();
        let mut terms = certificate.terms(start, &[vec![1]]);
        terms.push(ProductTerm {
            coefficient: F128::one(),
            factors: std::iter::once(2).chain(start..direct_end).collect(),
        });
        if shape.is_gf() {
            terms.push(ProductTerm {
                coefficient: write,
                factors: (write_start..start + reads.len()).collect(),
            });
        }
        Ok(Self {
            shape,
            rects,
            live,
            r_bit: points.0.to_vec(),
            omega,
            coverage,
            input,
            tau,
            degrees,
            reads,
            terms,
        })
    }

    pub fn degrees(&self) -> &[usize] {
        &self.degrees
    }
    pub fn input_claim(&self) -> F128 {
        self.input
    }
    pub fn read_count(&self) -> usize {
        self.reads.len()
    }
    pub fn shape(&self) -> &BinaryRecordShape {
        &self.shape
    }
    pub fn live(&self) -> usize {
        self.live
    }
    pub fn tau(&self) -> &[F128] {
        &self.tau
    }
    pub fn weights(&self) -> (&Omega, &[F128], F128) {
        (&self.omega, &self.r_bit, self.coverage)
    }
    pub fn reads(&self) -> &[BinaryRead] {
        &self.reads
    }
    pub fn terms(&self) -> &[ProductTerm] {
        &self.terms
    }

    pub fn member(&self, values: Vec<F128>) -> Result<RecordCheck<'_>, VerifierError> {
        if values.len() != self.read_count() {
            return Err(error("binary endpoint dimensions"));
        }
        Ok(RecordCheck {
            reduction: self,
            values,
        })
    }

    pub fn claims(
        &self,
        point: &[F128],
        values: &[F128],
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        self.shape
            .read_claims(&self.rects, point, self.reads.clone(), values, false)
    }
}

pub struct RecordCheck<'a> {
    reduction: &'a RecordReduction,
    values: Vec<F128>,
}

impl HostedMember for RecordCheck<'_> {
    fn absorbs_input(&self) -> bool {
        false
    }
    fn degrees(&self) -> &[usize] {
        self.reduction.degrees()
    }
    fn input_claim(&self) -> F128 {
        self.reduction.input_claim()
    }
    fn output_claims(&self) -> &[F128] {
        &self.values
    }
    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        let r = self.reduction;
        let live = prefix_mass(point, r.live)?;
        let weight = r.omega.evaluate(point, &r.r_bit)? + live * r.coverage;
        let mut values = Vec::with_capacity(RecordReduction::PUBLIC + self.values.len());
        values.extend([points::eq(point, &r.tau).map_err(error)?, live, weight]);
        values.extend_from_slice(&self.values);
        evaluate_products(
            &values,
            r.terms
                .iter()
                .map(|term| (term.coefficient, term.factors.iter().copied())),
        )
        .map_err(error)
    }
}
