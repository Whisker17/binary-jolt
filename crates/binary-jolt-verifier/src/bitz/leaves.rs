//! Query and leaf adapters of the integer section.
//!
//! Compilation visits catalog bits and bounded EX row tables, never the
//! trace. Split values bind the whole aggregate before the sparse prologue
//! draws coefficients. Only then does normalization expose native gathers.

mod compile;
mod source;
pub use compile::{rectangle_bits, rectangle_low_log, BigintChunk};
pub use source::LeafSource;
#[cfg(test)]
mod tests;

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{ProofPrime, Residue};
use jolt_field::F128;
use jolt_transcript::{grind_bits_for_loss, FieldTranscript, Transcript, SECURITY_BITS};
use thiserror::Error;

use super::bridge::claims::{Below, SourceId, SourceShape, VirtualBitClaim};
use super::bridge::weights::{Omega, OmegaTensor, TableBits};
use super::exponent::claims::{planned_claim_tables, BitClaim, ClaimTables, TensorTerm};
use super::piop::{IntegerLayout, LogicalBitQuery};
use super::plan::Levels;
use super::tensor::CoefficientTensor;
use crate::points::equality_table;
use crate::transcript::{absorb, Fields128};

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LeavesError {
    #[error("a query or leaf term does not have its planned dimension")]
    Dimension,
    #[error("a leaf names a table outside the planned original and auxiliary sources")]
    Table,
    #[error("the compact leaf weight exceeds the admitted table geometry")]
    Weight,
    #[error("expected {expected} split values, got {got}")]
    SplitCount { expected: usize, got: usize },
    #[error("split values do not sum to aggregate claim {claim}")]
    SplitSum { claim: usize },
    #[error("a sparse primitive endpoint has inconsistent source geometry")]
    Primitive,
    #[error("exponent claim identities differ from the planned combination")]
    Combination,
    #[error("the transcript rejected the exponent equation coefficient draw")]
    CombinationDraw,
}

/// The EX input retains the query's branded field and target. The caller
/// keeps the same q lease while the PIOP and exponent protocols execute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryTensor<'q> {
    pub tensor: CoefficientTensor<'q>,
    pub target: Residue<'q>,
}

pub fn query_tensor<'q>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    query: &LogicalBitQuery<'q>,
) -> Result<QueryTensor<'q>, LeavesError> {
    if query.point.len() != layout.log_bits() {
        return Err(LeavesError::Dimension);
    }
    Ok(QueryTensor {
        tensor: CoefficientTensor::new(
            query
                .point
                .iter()
                .map(|&r| [fq.sub(fq.one(), r), r])
                .collect(),
        ),
        target: query.value,
    })
}

/// An independently closed source class. Opcode records have distinct
/// pointer windows, even when they read the same native word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceClass {
    Native {
        opcode: MOpcode,
        source: SourceId,
    },
    Advice(MOpcode),
    Quotient(MOpcode),
    Gap(MOpcode),
    Auxiliary(usize),
    BigintAdvice {
        ordinal: usize,
        first_bit: u32,
        bits: TableBits,
    },
    BigintNative {
        ordinal: usize,
        source: SourceId,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PieceWeight {
    Original(Omega),
    Auxiliary(Vec<TensorTerm>),
    Offsets(Vec<(usize, Omega)>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub class: PieceClass,
    pub weight: PieceWeight,
}

impl Piece {
    fn new(class: PieceClass) -> Self {
        let weight = match class {
            PieceClass::Auxiliary(_) => PieceWeight::Auxiliary(Vec::new()),
            PieceClass::BigintNative { .. } => PieceWeight::Offsets(Vec::new()),
            PieceClass::Native { .. }
            | PieceClass::Advice(_)
            | PieceClass::BigintAdvice { .. }
            | PieceClass::Quotient(_)
            | PieceClass::Gap(_) => PieceWeight::Original(Omega::default()),
        };
        Self { class, weight }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledClaim {
    pieces: Vec<Piece>,
    constant: F128,
    value: F128,
}

impl CompiledClaim {
    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }
    pub fn constant(&self) -> F128 {
        self.constant
    }
    pub fn value(&self) -> F128 {
        self.value
    }
    pub fn split_count(&self) -> usize {
        split_arity(self.pieces.len())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledLeaves {
    claims: Vec<CompiledClaim>,
}

impl CompiledLeaves {
    pub fn claims(&self) -> &[CompiledClaim] {
        &self.claims
    }
    pub fn split_count(&self) -> usize {
        self.claims.iter().map(CompiledClaim::split_count).sum()
    }

    /// The payload includes every multi-class aggregate's values, in claim
    /// order then first catalog-source appearance. Absorption precedes all
    /// sum checks and exposes no coefficients or consumer endpoints on failure.
    pub fn bind<T: Transcript>(
        self,
        splits: &[F128],
        transcript: &mut T,
    ) -> Result<BoundLeaves, LeavesError> {
        let expected = self.split_count();
        let payload = Fields128::new(splits, expected).map_err(|_| LeavesError::SplitCount {
            expected,
            got: splits.len(),
        })?;
        absorb(transcript, &payload);
        let mut sent = splits.iter();
        let mut pieces = Vec::new();
        for (index, claim) in self.claims.into_iter().enumerate() {
            let target = claim.value + claim.constant;
            let values = match claim.pieces.len() {
                0 => Vec::new(),
                1 => vec![target],
                count => sent.by_ref().take(count).copied().collect(),
            };
            if values.iter().copied().sum::<F128>() != target {
                return Err(LeavesError::SplitSum { claim: index });
            }
            pieces.extend(
                claim
                    .pieces
                    .into_iter()
                    .zip(values)
                    .map(|(piece, value)| BoundPiece { piece, value }),
            );
        }
        Ok(BoundLeaves { pieces })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundPiece {
    pub piece: Piece,
    pub value: F128,
}

impl BoundPiece {
    fn is_decoder(&self) -> bool {
        matches!(
            self.piece.class,
            PieceClass::Quotient(_) | PieceClass::Gap(_)
        )
    }
}

/// Split-bound leaves, available to the sparse members. Q and G remain decoder
/// inputs; tagged-G's z bit has already been separated onto ShouldBranch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundLeaves {
    pieces: Vec<BoundPiece>,
}

impl BoundLeaves {
    pub fn decoder_inputs(&self) -> impl Iterator<Item = &BoundPiece> + Clone {
        self.pieces.iter().filter(|piece| piece.is_decoder())
    }

    pub fn pieces(&self) -> &[BoundPiece] {
        &self.pieces
    }

    /// Verify the decoder inputs and normalize the resulting primitive
    /// endpoints with the leaf endpoints before registration.
    /// The returned native claims use the primitive source identities and
    /// scalar bit-zero weights; Advice and Auxiliary retain their own roots.
    pub fn normalize(
        self,
        sparse: impl FnOnce(&[BoundPiece]) -> Result<SparseEndpoints, LeavesError>,
    ) -> Result<NormalizedLeaves, LeavesError> {
        let (leaves, decoder) = self.split_decoder();
        let endpoints = sparse(&decoder)?;
        leaves.normalize_endpoints(endpoints)
    }

    pub fn split_decoder(self) -> (Self, Vec<BoundPiece>) {
        let (decoder, pieces) = self.pieces.into_iter().partition(BoundPiece::is_decoder);
        (Self { pieces }, decoder)
    }

    pub fn normalize_endpoints(
        self,
        sparse: SparseEndpoints,
    ) -> Result<NormalizedLeaves, LeavesError> {
        let mut out = NormalizedLeaves::default();
        for bound in self.pieces {
            match (bound.piece.class, bound.piece.weight) {
                (PieceClass::Native { opcode, source }, PieceWeight::Original(omega)) => {
                    out.native.push(PrimitiveEndpoint {
                        opcode,
                        claim: VirtualBitClaim {
                            source,
                            omega,
                            value: bound.value,
                        },
                    });
                }
                (PieceClass::Advice(opcode), PieceWeight::Original(omega)) => {
                    out.advice.push(AdviceEndpoint {
                        kind: AdviceKind::M(opcode),
                        omega,
                        value: bound.value,
                    });
                }
                (
                    PieceClass::BigintAdvice {
                        ordinal,
                        first_bit,
                        bits,
                    },
                    PieceWeight::Original(omega),
                ) => {
                    out.advice.push(AdviceEndpoint {
                        kind: AdviceKind::Bigint {
                            ordinal,
                            first_bit,
                            bits,
                        },
                        omega,
                        value: bound.value,
                    });
                }
                (PieceClass::BigintNative { ordinal, source }, PieceWeight::Offsets(weights)) => {
                    out.bigint_native.push(BigintNativeEndpoint {
                        ordinal,
                        source,
                        weights,
                        value: bound.value,
                    });
                }
                (PieceClass::Auxiliary(_), PieceWeight::Auxiliary(terms)) => {
                    out.auxiliary.push(AuxiliaryEndpoint {
                        terms,
                        value: bound.value,
                    });
                }
                (
                    PieceClass::Quotient(_) | PieceClass::Gap(_),
                    PieceWeight::Original(_) | PieceWeight::Auxiliary(_),
                ) => {}
                (
                    PieceClass::Native { .. }
                    | PieceClass::Advice(_)
                    | PieceClass::BigintAdvice { .. },
                    PieceWeight::Auxiliary(_),
                )
                | (
                    PieceClass::BigintNative { .. },
                    PieceWeight::Original(_) | PieceWeight::Auxiliary(_),
                )
                | (PieceClass::Auxiliary(_), PieceWeight::Original(_))
                | (
                    PieceClass::Native { .. }
                    | PieceClass::Advice(_)
                    | PieceClass::BigintAdvice { .. }
                    | PieceClass::Quotient(_)
                    | PieceClass::Gap(_)
                    | PieceClass::Auxiliary(_),
                    PieceWeight::Offsets(_),
                ) => return Err(LeavesError::Primitive),
            }
        }
        out.append_sparse(sparse)?;
        Ok(out)
    }
}

impl NormalizedLeaves {
    pub fn append_sparse(&mut self, endpoints: SparseEndpoints) -> Result<(), LeavesError> {
        for endpoint in endpoints.native {
            if endpoint.claim.source.shape() == SourceShape::Scalar
                && !endpoint.claim.omega.is_scalar()
            {
                return Err(LeavesError::Primitive);
            }
            self.native.push(endpoint);
        }
        for digit in endpoints.positions {
            self.native.push(digit.normalize()?);
        }
        self.advice.extend(endpoints.advice);
        Ok(())
    }
}

/// The sparse members' verified primitive outputs, including advice, Pos and
/// flag endpoints from the claims that close incoming Q/G values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseEndpoints {
    pub native: Vec<PrimitiveEndpoint>,
    pub advice: Vec<AdviceEndpoint>,
    pub positions: Vec<PositionDigitEndpoint>,
}

/// A sparse digit-point endpoint. Its one-hot view is expanded through
/// seven stored indicators and the affine zero term by the primitive source's
/// `native_claim`, at the bridge's existing word-bit point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PositionDigitEndpoint {
    pub opcode: MOpcode,
    pub digit: Below<2>,
    pub record_point: Vec<F128>,
    pub digit_point: [F128; 3],
    pub value: F128,
}

impl PositionDigitEndpoint {
    pub fn normalize(self) -> Result<PrimitiveEndpoint, LeavesError> {
        let mut table = equality_table(&self.digit_point).map_err(|_| LeavesError::Dimension)?;
        table.resize(64, F128::default());
        let tensor = OmegaTensor::new(0, self.record_point, TableBits::Word, table)
            .map_err(|_| LeavesError::Weight)?;
        let omega = Omega::tensors(vec![tensor]).map_err(|_| LeavesError::Weight)?;
        Ok(PrimitiveEndpoint {
            opcode: self.opcode,
            claim: VirtualBitClaim {
                source: SourceId::PositionOneHot(self.digit),
                omega,
                value: self.value,
            },
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimitiveEndpoint {
    pub opcode: MOpcode,
    pub claim: VirtualBitClaim,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdviceKind {
    M(MOpcode),
    Bigint {
        ordinal: usize,
        first_bit: u32,
        bits: TableBits,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdviceEndpoint {
    pub kind: AdviceKind,
    pub omega: Omega,
    pub value: F128,
}

/// One value and a compact weight for each public cycle offset it covers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintNativeEndpoint {
    pub ordinal: usize,
    pub source: SourceId,
    pub weights: Vec<(usize, Omega)>,
    pub value: F128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuxiliaryEndpoint {
    pub terms: Vec<TensorTerm>,
    pub value: F128,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NormalizedLeaves {
    pub native: Vec<PrimitiveEndpoint>,
    pub advice: Vec<AdviceEndpoint>,
    pub auxiliary: Vec<AuxiliaryEndpoint>,
    pub bigint_native: Vec<BigintNativeEndpoint>,
}

/// Compiled term counts for each native parent and each original-root advice piece.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintLayoutTerms {
    pub native: Vec<(SourceId, Vec<(usize, usize)>)>,
    pub advice: Vec<(u32, usize)>,
}

/// The two column layouts that P1 can choose for the scoped class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintLeafTerms {
    pub whole: BigintLayoutTerms,
    pub split: BigintLayoutTerms,
}

/// Geometry of the combined equation before proof-dependent challenges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafSchedule {
    pub split_count: usize,
    pub decoder_count: usize,
    pub native_endpoints: Vec<(MOpcode, SourceId)>,
    pub combined_classes: Vec<PieceClass>,
}

impl LeafSchedule {
    pub(crate) fn new(layout: &IntegerLayout, levels: &Levels) -> Result<Self, LeavesError> {
        let classes = planned_classes(layout, levels)?;
        let decoder_count = classes
            .iter()
            .filter(|class| matches!(class, PieceClass::Quotient(_) | PieceClass::Gap(_)))
            .count();
        Ok(Self {
            split_count: split_arity(classes.len()),
            decoder_count,
            native_endpoints: native_endpoints(classes.iter().copied()).collect(),
            combined_classes: classes,
        })
    }

    /// Reports the physical term counts after checking the capacity charge.
    #[cfg(feature = "test-utils")]
    pub fn bigint_terms(
        layout: &IntegerLayout,
        levels: &Levels,
    ) -> Result<BigintLeafTerms, LeavesError> {
        let mut blocks = layout.bigint_blocks();
        let (Some((_, block)), None) = (blocks.next(), blocks.next()) else {
            return Err(LeavesError::Dimension);
        };
        let row_log = levels.first().ok_or(LeavesError::Dimension)?.r() as usize;
        let index = layout
            .blocks()
            .iter()
            .position(|span| span.kind == block.kind)
            .ok_or(LeavesError::Dimension)?;
        let capacity = u32::try_from(layout.capacity(index)).map_err(|_| LeavesError::Dimension)?;
        compile::bigint_terms(block, capacity, row_log)
    }
}

fn planned_classes(
    layout: &IntegerLayout,
    levels: &Levels,
) -> Result<Vec<PieceClass>, LeavesError> {
    // The first level's left leaf and parity use the same column point and
    // row exponent, so the combination compiles a single original tensor.
    let original_row_log = levels.first().map(|first| usize::from(first.r()));
    compile::classes_for_tables(
        layout,
        levels,
        planned_claim_tables(levels)
            .into_iter()
            .flat_map(|claim| claim.tables),
        original_row_log.as_slice(),
    )
}

/// Wire count for a standalone equation in a compiler fixture.
#[cfg(any(test, feature = "test-utils"))]
pub fn split_count(
    layout: &IntegerLayout,
    levels: &Levels,
    claim: &BitClaim,
) -> Result<usize, LeavesError> {
    let classes = compile::classes(layout, levels, &claim.terms)?;
    Ok(split_arity(classes.len()))
}

#[cfg(any(test, feature = "test-utils"))]
pub fn compile(
    layout: &IntegerLayout,
    levels: &Levels,
    claims: &[BitClaim],
) -> Result<CompiledLeaves, LeavesError> {
    let claims = claims
        .iter()
        .map(|claim| compile::borrowed_claim(layout, levels, &claim.terms, claim.value))
        .collect::<Result<_, _>>()?;
    Ok(CompiledLeaves { claims })
}

/// The discrepancy is linear in the fresh coefficient vector, with
/// Schwartz–Zippel loss one over the full binary field.
pub fn combination_grind_bits<T: FieldTranscript<F128>>() -> Result<u32, LeavesError> {
    grind_bits_for_loss(1, T::challenge_set(), SECURITY_BITS).map_err(|_| LeavesError::Combination)
}

pub(crate) const fn combination_transcript_bytes(equations: u64) -> (u64, u64) {
    (0, equations * size_of::<u128>() as u64)
}

/// Fixes the ordered exponent equations, then draws one independent
/// coefficient per equation before source splitting.
pub fn combine<T: FieldTranscript<F128>>(
    layout: &IntegerLayout,
    levels: &Levels,
    claims: &[BitClaim],
    transcript: &mut T,
) -> Result<CompiledLeaves, LeavesError> {
    let planned = planned_claim_tables(levels);
    if planned.len() != claims.len()
        || planned.iter().zip(claims).any(|(expected, claim)| {
            expected.kind != claim.kind
                || expected.level != claim.level
                || !expected
                    .tables
                    .iter()
                    .copied()
                    .eq(claim.terms.iter().map(|term| term.table))
        })
    {
        return Err(LeavesError::Combination);
    }
    if planned.is_empty() {
        return Ok(CompiledLeaves { claims: Vec::new() });
    }
    let coefficients = draw_combination(&planned, transcript)?;
    let aggregate = compile::combine_equations(layout, levels, claims, coefficients)?;
    Ok(CompiledLeaves {
        claims: vec![aggregate],
    })
}

pub(super) fn from_combined_terms(
    layout: &IntegerLayout,
    levels: &Levels,
    schedule: &LeafSchedule,
    terms: Vec<TensorTerm>,
    value: F128,
) -> Result<CompiledLeaves, LeavesError> {
    if terms.is_empty() {
        return Ok(CompiledLeaves { claims: Vec::new() });
    }
    let aggregate =
        compile::from_combined_terms(layout, levels, &schedule.combined_classes, terms, value)?;
    Ok(CompiledLeaves {
        claims: vec![aggregate],
    })
}

pub(super) fn draw_combination<T: FieldTranscript<F128>>(
    planned: &[ClaimTables],
    transcript: &mut T,
) -> Result<Vec<F128>, LeavesError> {
    // The supported transcript draws from all of H, where loss one needs no nonce.
    if combination_grind_bits::<T>()? != 0 {
        return Err(LeavesError::Combination);
    }
    transcript
        .challenge_vector(planned.len())
        .map_err(|_| LeavesError::CombinationDraw)
}

fn split_arity(classes: usize) -> usize {
    if classes > 1 {
        classes
    } else {
        0
    }
}

#[cfg(feature = "test-utils")]
pub(crate) fn original_native_sources(opcode: MOpcode) -> impl Iterator<Item = SourceId> {
    native_endpoints(
        compile::original_sources(opcode)
            .into_iter()
            .map(move |source| source.class(opcode)),
    )
    .map(|(_, source)| source)
}

fn native_endpoints(
    classes: impl Iterator<Item = PieceClass>,
) -> impl Iterator<Item = (MOpcode, SourceId)> {
    classes.filter_map(|class| match class {
        PieceClass::Native { opcode, source } => Some((opcode, source)),
        PieceClass::Advice(_)
        | PieceClass::BigintAdvice { .. }
        | PieceClass::BigintNative { .. }
        | PieceClass::Quotient(_)
        | PieceClass::Gap(_)
        | PieceClass::Auxiliary(_) => None,
    })
}
