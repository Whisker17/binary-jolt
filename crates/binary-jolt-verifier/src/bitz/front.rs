//! The staged integer prelude and its original-root endpoint adapters.
//!
//! The q lease spans the PIOP and exponent reduction. Compilation binds every
//! split before the sparse prologue; only its normalized endpoints enter native gathers.

#[cfg(test)]
mod capacity;
#[cfg(test)]
mod tests;

pub use super::prepared::plan_records;

use super::{
    auxiliary::{self, AuxCommitted, AuxError},
    bridge::weights::{Omega, TableBits},
    exponent::{self, batch::Batch, claims::planned_claim_tables, BitzError, PublicInput},
    leaves::{self, AdviceKind, BoundPiece, LeavesError, NormalizedLeaves},
    piop::{LayoutError, PiopError},
    plan::{BitzPlan, BitzVersion, PlanError},
    prepared::{select_records, ArithmeticShape, PreparedInteger},
    prime::{self, PrimeError},
    proof::{ArithmeticProof, IntegerProof},
    sparse::SparseError,
};
use crate::{
    chains::Chains,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::{StreamPhases, VectorChallenges, VectorVerifier},
    proof::stream::Stream,
    stages::link::keccak::{framework::KeccakChain, stream::NativeReader},
    stages::reduce::cycles::family::{TensorClaim, TensorRead, Window},
    statement::FamilyDescriptor,
    transcript::SessionTranscript,
};
use binary_jolt_arith::family::pointer::packed::RecordSpan;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::UpperCells;
use binary_jolt_integer::LeaseError;
use binary_jolt_keccak::{Adapter, VerificationClaim};
use jolt_field::{Zero, F128};

use std::cell::RefCell;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum FrontError {
    #[error("integer messages disagree with the public placement")]
    Shape,
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    Prime(#[from] PrimeError),
    #[error(transparent)]
    Piop(#[from] PiopError),
    #[error(transparent)]
    Exponent(#[from] BitzError),
    #[error(transparent)]
    Keccak(Box<BinaryJoltVerifierError>),
    #[error(transparent)]
    Leaves(#[from] LeavesError),
    #[error(transparent)]
    Sparse(#[from] SparseError),
    #[error(transparent)]
    Auxiliary(#[from] AuxError),
    #[error(transparent)]
    Lease(#[from] LeaseError),
}

/// P1–P8 from the declared opcode capacities and admitted pointer.
pub fn plan(families: &FamilyDescriptor) -> Result<Option<BitzPlan>, FrontError> {
    let (placement, log_T) = PreparedInteger::placement(families).map_err(|_| FrontError::Shape)?;
    let version = families.bitz_version();
    select_records(placement.capacities(), log_T, &version)?
        .1
        .map(|plan| plan.with_admitted_pointer(placement, None))
        .transpose()
        .map_err(FrontError::from)
}

/// Direct advice functionals on the unified original root. Each logical
/// 64-bit row reads its low `2^s` bits from its word in its live-rank span.
/// A wide record reads the next `2^t` bits from a separate upper slot under
/// `UpperCells::Segment` or from its word's odd cells under `UpperCells::InWord`.
/// A narrow interleaved word reads only its even cells. Its odd cells have
/// zero weight.
pub fn advice_claims(
    placement: &RecordPlacement,
    normalized: &NormalizedLeaves,
) -> Result<Vec<TensorClaim>, FrontError> {
    if !normalized
        .advice
        .iter()
        .any(|endpoint| matches!(endpoint.kind, AdviceKind::M(_)))
    {
        return Ok(Vec::new());
    }
    let (spans, _) = placement.record_rects().ok_or(FrontError::Shape)?;
    let layout = placement.advice().ok_or(FrontError::Shape)?;
    let shared = 1usize << layout.shared_log_stride();
    let in_word = layout.upper_cells() == Some(UpperCells::InWord);

    let mut out = Vec::with_capacity(normalized.advice.len());
    for endpoint in &normalized.advice {
        let AdviceKind::M(opcode) = endpoint.kind else {
            continue;
        };
        let omega: Omega = endpoint
            .omega
            .on_tiles(opcode, placement)
            .map_err(|_| FrontError::Shape)?;
        let tensors = omega.table_tensors();
        let mut claim = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            let start = tensor.start() as u64;
            let log = tensor.local_log();
            let coefficient = tensor.coefficient;
            let point = tensor.point();
            let low_only = tensor.bits() == TableBits::Scalar;
            let (span, _) = spans.locate(start, 0).map_err(|_| FrontError::Shape)?;
            let wide = layout.upper_rank(start).is_some();
            let has_upper = !low_only && !in_word && wide;
            let shared_point = (has_upper && !point.is_empty()).then(|| Arc::new(point.to_vec()));
            let mut append = |span: &RecordSpan, local: u64, mut windows: Vec<Window>| {
                if log as u32 > span.log_records || local >> log << log != local {
                    return Err(FrontError::Shape);
                }
                if let Some(owner) = &shared_point {
                    windows.push(Window::SharedEq(Arc::clone(owner)));
                } else if !point.is_empty() {
                    windows.push(Window::Eq(point.to_vec()));
                }
                let high = span.log_records as usize - log;
                if high > 0 {
                    windows.push(
                        Window::vertex((local >> log) as usize, high).ok_or(FrontError::Shape)?,
                    );
                }
                claim.push(TensorRead {
                    rect: span.rect,
                    windows,
                    omitted: Vec::new(),
                });
                Ok(())
            };
            let scaled = |&v: &F128| coefficient * v;
            let segment = |offset: usize, width: usize| {
                let mut table = Vec::with_capacity(tensor.low_records() * width);
                for row in tensor.bit_tables() {
                    let cells = row.get(offset..offset + width).ok_or(FrontError::Shape)?;
                    table.extend(cells.iter().map(scaled));
                }
                Ok::<_, FrontError>(Window::Table(table))
            };
            let mut windows = Vec::with_capacity(4);
            if low_only {
                // A scalar row selects cell zero, including in interleaved words.
                windows.push(
                    Window::vertex(0, layout.word_log_stride() as usize)
                        .ok_or(FrontError::Shape)?,
                );
                windows.push(Window::Table(tensor.table().iter().map(scaled).collect()));
            } else if in_word && wide {
                let mut table = Vec::with_capacity(2 * shared * tensor.low_records());
                for row in tensor.bit_tables() {
                    let (lo, rest) = row.split_at_checked(shared).ok_or(FrontError::Shape)?;
                    let hi = rest.get(..shared).ok_or(FrontError::Shape)?;
                    for (a, b) in lo.iter().zip(hi) {
                        table.push(scaled(a));
                        table.push(scaled(b));
                    }
                }
                windows.push(Window::Table(table));
            } else {
                if in_word {
                    windows.push(Window::vertex(0, 1).ok_or(FrontError::Shape)?);
                }
                if shared == TableBits::Word.width() {
                    // The scalar factor has no variables, so the record point starts
                    // at the same coordinate as for a pre-scaled table.
                    let (owner, offset) = tensor.table_owner();
                    let range = offset..offset + tensor.table().len();
                    windows.push(Window::shared_table(owner, range).ok_or(FrontError::Shape)?);
                    windows.push(Window::Table(vec![coefficient]));
                } else {
                    windows.push(segment(0, shared)?);
                }
            }
            append(span, start - span.first, windows)?;
            if has_upper {
                let (upper, local) = placement.upper_span(start).ok_or(FrontError::Shape)?;
                let mut windows = Vec::with_capacity(3);
                windows.push(segment(shared, 1 << upper.log_width)?);
                append(&upper, local, windows)?;
            }
        }
        if claim.is_empty() {
            let rect = spans.spans().first().ok_or(FrontError::Shape)?.rect;
            claim.push(TensorRead {
                rect,
                windows: vec![
                    Window::Table(vec![F128::zero()]),
                    Window::vertex(0, (rect.log_columns + rect.log_rows) as usize)
                        .ok_or(FrontError::Shape)?,
                ],
                omitted: Vec::new(),
            });
        }
        out.push(TensorClaim {
            reads: claim,
            value: endpoint.value,
        });
    }
    Ok(out)
}

pub struct IntegerFront {
    pub normalized: NormalizedLeaves,
    pub(crate) decoder: Vec<BoundPiece>,
    pub(crate) auxiliary: Option<AuxCommitted>,
}

pub fn verify<T: SessionTranscript>(
    families: &FamilyDescriptor,
    proof: &IntegerProof,
    transcript: &mut T,
) -> Result<IntegerFront, FrontError> {
    let placement = families.integer_placement().ok_or(FrontError::Shape)?;
    if proof.coverage.counts != *placement.counts()
        || proof.registration != families.registration_digest()
    {
        return Err(FrontError::Shape);
    }
    let prepared = PreparedInteger::new(families).map_err(|_| FrontError::Shape)?;
    verify_prepared(
        families,
        &prepared,
        proof,
        transcript,
        None::<(_, _, &mut VectorVerifier<'_>)>,
    )
}

/// Verifies an Xbigint `ArithmeticProof` against `families` and advances
/// `transcript` identically to the verifier.
pub fn verify_bigint_arithmetic<T: SessionTranscript>(
    families: &FamilyDescriptor,
    proof: &ArithmeticProof,
    transcript: &mut T,
) -> Result<IntegerFront, FrontError> {
    let shape = families
        .bigint_arithmetic
        .as_deref()
        .ok_or(FrontError::Shape)?;
    verify_arithmetic(
        shape,
        &BitzVersion::XBIGINT,
        proof,
        transcript,
        None::<(_, _, &mut VectorVerifier<'_>)>,
    )
}

pub(crate) fn verify_prepared<B: AsRef<[u8]>, T: SessionTranscript>(
    families: &FamilyDescriptor,
    prepared: &PreparedInteger,
    proof: &IntegerProof<B>,
    transcript: &mut T,
    chains: Option<(
        Chains<'_>,
        &mut KeccakChain<'_>,
        &mut impl VectorChallenges<T>,
    )>,
) -> Result<IntegerFront, FrontError> {
    let (Some(shape), Some(arithmetic)) = (prepared.arithmetic(), proof.arithmetic.as_ref()) else {
        if proof.arithmetic.is_some() {
            return Err(FrontError::Shape);
        }
        return empty_front(families);
    };
    if shape.layout.is_bigint() {
        return Err(FrontError::Shape);
    }
    verify_arithmetic(shape, prepared.version(), arithmetic, transcript, chains)
}

fn empty_front(families: &FamilyDescriptor) -> Result<IntegerFront, FrontError> {
    if families
        .integer_placement()
        .is_none_or(|placement| placement.pointer().is_some())
    {
        return Err(FrontError::Shape);
    }
    Ok(IntegerFront {
        normalized: NormalizedLeaves::default(),
        decoder: Vec::new(),
        auxiliary: None,
    })
}

pub fn verify_prepared_stream<T: SessionTranscript>(
    families: &FamilyDescriptor,
    prepared: &PreparedInteger,
    stream: &mut Stream<'_>,
    transcript: &mut T,
    chains: Option<(Chains<'_>, &mut KeccakChain<'_>, &mut StreamPhases)>,
) -> Result<IntegerFront, BinaryJoltVerifierError> {
    let Some(shape) = prepared.arithmetic() else {
        return Ok(empty_front(families)?);
    };
    if shape.layout.is_bigint() {
        return Err(FrontError::Shape.into());
    }
    verify_arithmetic_stream(shape, prepared.version(), stream, transcript, chains)
}

pub(crate) fn verify_arithmetic<B: AsRef<[u8]>, T: SessionTranscript>(
    shape: &ArithmeticShape,
    version: &BitzVersion,
    arithmetic: &ArithmeticProof<B>,
    transcript: &mut T,
    chains: Option<(
        Chains<'_>,
        &mut KeccakChain<'_>,
        &mut impl VectorChallenges<T>,
    )>,
) -> Result<IntegerFront, FrontError> {
    let ArithmeticShape {
        plan,
        layout,
        auxiliary,
        ..
    } = shape;
    if !version.includes_xbigint() && layout.is_bigint() {
        return Err(FrontError::Shape);
    }
    let modulus =
        prime::verify_planned(transcript, &plan.schedule, version, arithmetic.prime_nonce)?;
    modulus.with_lease(|fq| {
        let query = transcript.integer_query(&fq, layout, &arithmetic.piop)?;
        let tensor = leaves::query_tensor(&fq, layout, &query)?;
        let source = auxiliary.clone();
        let auxiliary = auxiliary::commit_session(
            source,
            arithmetic
                .auxiliary
                .as_ref()
                .map(|proof| proof.commitment.as_ref()),
            transcript,
        )?;
        let input = PublicInput {
            prime: fq,
            tensor: &tensor.tensor,
            target: tensor.target,
            levels: &plan.schedule.levels,
        };
        let mut reader = Stream::new(arithmetic.exponent.as_ref(), 0);
        verify_exponent(
            shape,
            input,
            auxiliary,
            &arithmetic.partials,
            (&mut reader, Some(&arithmetic.splits)),
            transcript,
            chains.map(|(plan, chain, vectors)| (plan, chain, PhaseInput::Component(vectors))),
        )
    })?
}

pub fn verify_arithmetic_stream<T: SessionTranscript>(
    shape: &ArithmeticShape,
    version: &BitzVersion,
    stream: &mut Stream<'_>,
    transcript: &mut T,
    chains: Option<(Chains<'_>, &mut KeccakChain<'_>, &mut StreamPhases)>,
) -> Result<IntegerFront, BinaryJoltVerifierError> {
    if !version.includes_xbigint() && shape.layout.is_bigint() {
        return Err(FrontError::Shape.into());
    }
    let schedule = &shape.plan.schedule;
    let modulus = prime::verify_stream(transcript, schedule, version, stream)?;
    modulus
        .with_lease(|fq| {
            let query = transcript.integer_query_stream(&fq, &shape.layout, stream)?;
            let tensor =
                leaves::query_tensor(&fq, &shape.layout, &query).map_err(FrontError::from)?;
            let auxiliary = auxiliary::commit_stream(shape.auxiliary.clone(), stream, transcript)?;
            let input = PublicInput {
                prime: fq,
                tensor: &tensor.tensor,
                target: tensor.target,
                levels: &schedule.levels,
            };
            let partials = stream.raw_u128(shape.terminal_columns)?;
            verify_exponent(
                shape,
                input,
                auxiliary,
                &partials,
                (stream, None),
                transcript,
                chains.map(|(plan, chain, phases)| {
                    (
                        plan,
                        chain,
                        PhaseInput::<VectorVerifier<'_>>::Stream(phases),
                    )
                }),
            )
            .map_err(|error| {
                if let FrontError::Exponent(BitzError::Wire { at, error }) = error {
                    BinaryJoltVerifierError::Wire { at, error: *error }
                } else if let FrontError::Keccak(error) = error {
                    *error
                } else {
                    error.into()
                }
            })
        })
        .map_err(FrontError::from)?
}

enum PhaseInput<'a, V> {
    Component(&'a mut V),
    Stream(&'a mut StreamPhases),
}

fn verify_exponent<T: SessionTranscript>(
    shape: &ArithmeticShape,
    input: PublicInput<'_, '_>,
    auxiliary: Option<AuxCommitted>,
    partials: &[u128],
    (reader, component_splits): (&mut Stream<'_>, Option<&[F128]>),
    transcript: &mut T,
    chains: Option<(
        Chains<'_>,
        &mut KeccakChain<'_>,
        PhaseInput<'_, impl VectorChallenges<T>>,
    )>,
) -> Result<IntegerFront, FrontError> {
    let ArithmeticShape { layout, leaves, .. } = shape;
    let batch = Batch::new(input.levels);
    let keccak_error = |error| FrontError::Keccak(Box::new(error));
    let finish = |opened, reader: &mut Stream<'_>, transcript: &mut T| {
        let (terms, value) = if let Some(opened) = opened {
            let coefficients =
                leaves::draw_combination(&planned_claim_tables(input.levels), transcript)?;
            batch.combine_opened(&input, &opened, partials, coefficients)?
        } else {
            (Vec::new(), F128::zero())
        };
        let compiled = leaves::from_combined_terms(layout, input.levels, leaves, terms, value)?;
        let sent;
        let splits = if let Some(splits) = component_splits {
            reader
                .finish()
                .map_err(|_| BitzError::Decode(ProofDecodeError::TrailingBytes))?;
            splits
        } else {
            sent = reader.vector(leaves.split_count).map_err(BitzError::wire)?;
            &sent
        };
        let bound = compiled.bind(splits, transcript)?;
        let (leaves, decoder) = bound.split_decoder();
        let normalized = leaves.normalize_endpoints(Default::default())?;
        Ok::<_, FrontError>((normalized, decoder))
    };
    let opened = if let Some((plan, chain, vectors)) = chains {
        let (root, tensors) =
            exponent::open_root(&input, partials, reader, transcript)?.ok_or(FrontError::Shape)?;
        let run = |mut adapter: Adapter<'_, T>,
                   claim: VerificationClaim<'_>,
                   cursor: &RefCell<&mut Stream<'_>>,
                   ticks: Option<&[u8]>| {
            let (leaf, claim) = exponent::gkr::verify_chains(
                batch,
                plan,
                root,
                cursor,
                &mut adapter,
                claim,
                ticks,
            )?;
            let (normalized, decoder) = {
                let mut bitz = exponent::gkr::borrow_cursor(cursor)?;
                let opened = Some(exponent::bind_leaves(
                    batch,
                    &mut bitz,
                    leaf,
                    tensors,
                    adapter.transcript(),
                )?);
                finish(opened, &mut bitz, adapter.transcript())?
            };
            #[cfg(feature = "test-utils")]
            T::trial_keccak_middle(&mut adapter, &claim);
            let claims =
                binary_jolt_keccak::verify_tail(adapter, claim).map_err(BitzError::from)?;
            Ok::<_, FrontError>((normalized, decoder, claims))
        };
        let (normalized, decoder, routed) = match vectors {
            PhaseInput::Component(vectors) => {
                let mut routing = chain.routing((transcript, vectors)).map_err(keccak_error)?;
                let (native, ticks) = chain.input().map_err(|error| keccak_error(error.into()))?;
                let statement = routing
                    .native_statement(
                        &native.output_lanes,
                        &native.output_flags,
                        (transcript, vectors),
                    )
                    .map_err(keccak_error)?;
                let (adapter, claim) = binary_jolt_keccak::verify_head(
                    transcript,
                    &statement,
                    &native.reduction,
                    plan.ticked_keccak(),
                )
                .map_err(BitzError::from)?;
                let (normalized, decoder, claims) =
                    run(adapter, claim, &RefCell::new(reader), Some(ticks))?;
                let routed = routing
                    .finish(
                        &claims,
                        &native.output_lanes,
                        &native.output_flags,
                        &native.split,
                        transcript,
                    )
                    .map_err(keccak_error)?;
                (normalized, decoder, routed)
            }
            PhaseInput::Stream(phases) => {
                let routing = phases
                    .with(reader, transcript, |t, vectors| chain.routing((t, vectors)))
                    .map_err(keccak_error)?;
                let native = routing
                    .read_statement(transcript, phases, reader)
                    .map_err(keccak_error)?;
                let cursor = RefCell::new(&mut *reader);
                let mut keccak = NativeReader::new(&cursor);
                let result = binary_jolt_keccak::verify_head_stream(
                    transcript,
                    &native.statement,
                    &mut keccak,
                    plan.ticked_keccak(),
                )
                .map_err(BitzError::from)
                .map_err(FrontError::from)
                .and_then(|(adapter, claim)| run(adapter, claim, &cursor, None));
                keccak.finish().map_err(keccak_error)?;
                let (normalized, decoder, claims) = result?;
                let routed = native
                    .finish(&claims, transcript, reader)
                    .map_err(keccak_error)?;
                (normalized, decoder, routed)
            }
        };
        chain.set_native(routed);
        return Ok(IntegerFront {
            normalized,
            decoder,
            auxiliary,
        });
    } else if let Some((root, tensors)) = exponent::open_root(&input, partials, reader, transcript)?
    {
        let leaf = exponent::gkr::verify_forest(batch, root, reader, transcript)?;
        Some(exponent::bind_leaves(
            batch, reader, leaf, tensors, transcript,
        )?)
    } else {
        None
    };
    let (normalized, decoder) = finish(opened, reader, transcript)?;
    Ok(IntegerFront {
        normalized,
        decoder,
        auxiliary,
    })
}

impl IntegerFront {}
