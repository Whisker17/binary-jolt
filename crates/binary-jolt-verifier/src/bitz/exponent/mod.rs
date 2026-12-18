//! Recursive BitZ: the binary exponent GKR with parity CRT.
//!
//! Level k arranges its bits as `x_ij`, `s = i + R j`, and proves the partials
//! `T_j = sum_i lift(a_i) x_ij` modulo M = 2^128 - 1 by product forests
//! (`prod_i L(i,j) = g^T_j`) and modulo 2 by a parity claim at the final
//! left-leaf column point. Both sides lie below 2^128 when `q < 2^(128 - r_max)`, so together
//! they give exact equality. A nonterminal level's partial bits are the next
//! level's input; the terminal level discloses its partials.
//!
//! Transcript: [`bind_terminal_partials`] after the caller's
//! auxiliary commit session, then `IntegerBitz`, the shared column point,
//! the nonterminal roots, and the slot point. One arity-four forest reduces
//! the combined root to a padded leaf. The disclosed unpadded leaves and the
//! per-level parities give claims on the input bits (table 0) and on the
//! partial bits of each nonterminal level (table k + 1, at its [`AuxLayout`] offset).
//!
//! [`AuxLayout`]: crate::bitz::plan::AuxLayout

pub mod batch;
pub mod claims;
pub mod gkr;
pub mod proof;

use self::{
    batch::Batch,
    claims::BitClaim,
    gkr::{verify_forest, ForestClaim},
};
#[cfg(feature = "test-utils")]
use crate::chains::Chains;
use crate::{
    bitz::{
        generator::{inverse_q_power, pow_g, RowBases, RowSource},
        plan::{Level, Levels},
        tensor::CoefficientTensor,
    },
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::GrindBits,
    points::{equality_table, PointsError},
    proof::stream::Stream,
    transcript::{absorb, Integers128, PayloadError},
};
use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_keccak::Error as KeccakError;
#[cfg(feature = "test-utils")]
use binary_jolt_keccak::{verify_head, verify_tail, Claims, PermutationStatement, Proof};
#[cfg(feature = "test-utils")]
use core::cell::RefCell;
use jolt_field::F128;
use jolt_sumcheck::SumcheckError;
use jolt_transcript::{FieldTranscript, Transcript, VerificationError};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BitzError {
    #[error("the modulus is not below 2^(128 - r_max)")]
    Modulus,
    #[error("the tensor has {got} coordinates; the first level needs {expected}")]
    Tensor { expected: usize, got: usize },
    #[error("expected {expected} disclosed partials, got {got}")]
    Partials { expected: usize, got: usize },
    #[error("an absent integer family carries partials or proof bytes")]
    AbsentFamily,
    #[error("the disclosed partials miss the target")]
    Target,
    #[error("layer {layer}: the child product differs from the reduced claim")]
    LayerProduct { layer: usize },
    #[error("layer {layer}: the BitZ and Keccak terminals differ from the shared claim")]
    TickProduct { layer: usize },
    #[error(transparent)]
    Keccak(#[from] KeccakError),
    #[error("the unpadded leaf values do not reconstruct the reduced claim")]
    LeafClaim,
    #[error("a layer point has the wrong dimension")]
    PointShape,
    #[error("a grinding site is outside its admitted range")]
    Grind,
    #[error(transparent)]
    Decode(#[from] ProofDecodeError),
    #[error("exponent wire error at {at}: {error}")]
    Wire {
        at: usize,
        error: Box<ProofDecodeError>,
    },
    #[error(transparent)]
    Transcript(#[from] VerificationError),
    #[error(transparent)]
    Payload(#[from] PayloadError),
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError<F128>),
    #[error(transparent)]
    Points(#[from] PointsError),
}

impl BitzError {
    pub(super) fn wire(error: BinaryJoltVerifierError) -> Self {
        if let BinaryJoltVerifierError::Wire { at, error } = error {
            Self::Wire {
                at,
                error: Box::new(error),
            }
        } else {
            Self::Decode(ProofDecodeError::ProofShape)
        }
    }
}

fn difficulty(bits: u32) -> Result<Option<GrindBits>, BitzError> {
    if bits == 0 {
        Ok(None)
    } else {
        GrindBits::new(bits).map(Some).ok_or(BitzError::Grind)
    }
}

/// Everything the verifier knows before the BitZ phase: the proof prime, the
/// first level's coefficient tensor `a (x) c`, the target u and the planned
/// level chain.
#[derive(Clone, Copy, Debug)]
pub struct PublicInput<'a, 'q> {
    pub prime: ProofPrime<'q>,
    pub tensor: &'a CoefficientTensor<'q>,
    pub target: Residue<'q>,
    pub levels: &'a Levels,
}

impl<'q> PublicInput<'_, 'q> {
    /// Checks the instance shape and returns every level's tensor.
    pub fn level_tensors(&self) -> Result<Vec<CoefficientTensor<'q>>, BitzError> {
        if !self.levels.admits_modulus(self.prime.modulus().value()) {
            return Err(BitzError::Modulus);
        }
        let mut tensors = Vec::with_capacity(self.levels.len());
        let mut tensor = self.tensor.clone();
        for level in self.levels.as_slice() {
            if tensor.len_log() != usize::from(level.n()) {
                return Err(BitzError::Tensor {
                    expected: usize::from(level.n()),
                    got: tensor.len_log(),
                });
            }
            let next = tensor.next_level(&self.prime, usize::from(level.r()));
            tensors.push(std::mem::replace(&mut tensor, next));
        }
        Ok(tensors)
    }

    /// `sum_j c_j (T_j mod q) = u` in Fq at the terminal level.
    pub fn check_target(
        &self,
        terminal: Level,
        tensor: &CoefficientTensor<'q>,
        partials: &[u128],
    ) -> Result<(), BitzError> {
        if partials.len() != terminal.columns() {
            return Err(BitzError::Partials {
                expected: terminal.columns(),
                got: partials.len(),
            });
        }
        let columns = tensor.table(
            &self.prime,
            usize::from(terminal.r())..usize::from(terminal.n()),
        );
        let reduced = partials
            .iter()
            .map(|&partial| self.prime.reduce_u128(partial))
            .collect::<Vec<_>>();
        let sum = self
            .prime
            .sum_of_products(&columns, &reduced)
            .map_err(|_| BitzError::Target)?;
        if sum == self.target {
            Ok(())
        } else {
            Err(BitzError::Target)
        }
    }

    /// How each level's row bases are evaluated; `g^(-q)` is one
    /// exponentiation shared by every later level.
    pub fn row_sources(&self) -> Vec<RowSource> {
        self.row_source_iter().collect()
    }

    pub(super) fn row_source_iter(&self) -> impl ExactSizeIterator<Item = RowSource> {
        let count = self.levels.len();
        let inverse_q = (count > 1).then(|| inverse_q_power(self.prime.modulus().value()));
        (0..count).map(move |level| {
            if let (true, Some(inverse_q)) = (level > 0, inverse_q) {
                RowSource::Doubling { inverse_q }
            } else {
                RowSource::Direct
            }
        })
    }
}

/// Binds the disclosed terminal partials, after the caller's
/// auxiliary commit session.
pub fn bind_terminal_partials<T: Transcript>(
    transcript: &mut T,
    partials: &[u128],
) -> Result<(), PayloadError> {
    absorb(transcript, &Integers128::new(partials, partials.len())?);
    Ok(())
}

/// The terminal root `sum_j eq(kappa, j) g^T_j`: C products and C
/// exponentiations.
pub fn terminal_root(column_weights: &[F128], partials: &[u128]) -> F128 {
    column_weights
        .iter()
        .zip(partials)
        .map(|(&weight, &partial)| weight * pow_g(partial))
        .sum()
}

/// The checked bottom-layer point and endpoint values used to form bit equations.
pub(super) struct OpenedLeaves<'q> {
    pub(super) point: Vec<F128>,
    pub(super) values: Vec<F128>,
    pub(super) tensors: Vec<CoefficientTensor<'q>>,
}

/// Verifies the exponent and parity proofs and returns the bit claims they
/// reduce to; an absent family must come with no partials and no bytes.
pub fn verify<T: FieldTranscript<F128>>(
    input: &PublicInput<'_, '_>,
    partials: &[u128],
    proof: &[u8],
    transcript: &mut T,
) -> Result<Vec<BitClaim>, BitzError> {
    let Some(opened) = open_leaves(input, partials, proof, transcript)? else {
        return Ok(Vec::new());
    };
    opened.bit_claims(input, partials)
}

impl<'q> OpenedLeaves<'q> {
    fn bit_claims(
        &self,
        input: &PublicInput<'_, 'q>,
        partials: &[u128],
    ) -> Result<Vec<BitClaim>, BitzError> {
        let row_bases = input
            .levels
            .as_slice()
            .iter()
            .zip(&self.tensors)
            .zip(input.row_source_iter())
            .map(|((level, tensor), source)| {
                RowBases::new(&input.prime, tensor, usize::from(level.r()), source)
            })
            .collect::<Vec<_>>();
        Batch::new(input.levels).bit_claims(&self.point, &self.values, partials, &row_bases)
    }
}

/// Verifies a shared BitZ + Keccak GKR tick transcript through the canonical
/// `open_root` -> `verify_head` -> `gkr::verify_chains` -> `bind_leaves` -> `verify_tail`
/// path for cross-crate qualification tests.
#[cfg(feature = "test-utils")]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the canonical front::verify shared-tick verifier inputs"
)]
pub fn verify_joint_chains<T: FieldTranscript<F128>>(
    input: &PublicInput<'_, '_>,
    partials: &[u128],
    plan: Chains<'_>,
    statement: &PermutationStatement,
    keccak_proof: &Proof,
    bitz_proof: &[u8],
    tick_proof: &[u8],
    transcript: &mut T,
) -> Result<(Vec<BitClaim>, Claims), BitzError> {
    let batch = Batch::new(input.levels);
    let mut reader = Stream::new(bitz_proof, 0);
    let (root, tensors) =
        open_root(input, partials, &mut reader, transcript)?.ok_or(BitzError::AbsentFamily)?;
    let (mut adapter, claim) =
        verify_head(transcript, statement, keccak_proof, plan.ticked_keccak())?;
    let (leaf, claim) = gkr::verify_chains(
        batch,
        plan,
        root,
        &RefCell::new(&mut reader),
        &mut adapter,
        claim,
        Some(tick_proof),
    )?;
    let opened = bind_leaves(batch, &mut reader, leaf, tensors, adapter.transcript())?;
    reader.finish().map_err(BitzError::wire)?;
    let claims = verify_tail(adapter, claim)?;
    let bit_claims = opened.bit_claims(input, partials)?;
    Ok((bit_claims, claims))
}

pub(super) fn open_leaves<'q, T: FieldTranscript<F128>>(
    input: &PublicInput<'_, 'q>,
    partials: &[u128],
    proof: &[u8],
    transcript: &mut T,
) -> Result<Option<OpenedLeaves<'q>>, BitzError> {
    let mut reader = Stream::new(proof, 0);
    let Some((root, tensors)) = open_root(input, partials, &mut reader, transcript)? else {
        return if proof.is_empty() {
            Ok(None)
        } else {
            Err(BitzError::AbsentFamily)
        };
    };
    let batch = Batch::new(input.levels);
    let leaf = verify_forest(batch, root, &mut reader, transcript)?;
    let opened = bind_leaves(batch, &mut reader, leaf, tensors, transcript)?;
    reader
        .finish()
        .map_err(|_| BitzError::Decode(ProofDecodeError::TrailingBytes))?;
    Ok(Some(opened))
}

pub(super) fn open_root<'q, T: FieldTranscript<F128>>(
    input: &PublicInput<'_, 'q>,
    partials: &[u128],
    reader: &mut Stream<'_>,
    transcript: &mut T,
) -> Result<Option<(ForestClaim, Vec<CoefficientTensor<'q>>)>, BitzError> {
    let Some(terminal) = input.levels.terminal() else {
        return if partials.is_empty() {
            Ok(None)
        } else {
            Err(BitzError::AbsentFamily)
        };
    };
    let tensors = input.level_tensors()?;
    let terminal_tensor = tensors.last().ok_or(BitzError::PointShape)?;
    input.check_target(terminal, terminal_tensor, partials)?;
    bind_terminal_partials(transcript, partials)?;
    let batch = Batch::new(input.levels);
    let columns = draw_point(
        batch.column_log(),
        batch.root_grind_bits::<T>()?,
        reader,
        transcript,
    )?;
    let asserted_roots = reader
        .vector(batch.asserted_root_count())
        .map_err(BitzError::wire)?;
    batch.bind_roots(transcript, &asserted_roots)?;
    let terminal_columns = columns
        .get(..usize::from(terminal.column_log()))
        .ok_or(BitzError::PointShape)?;
    let terminal_root = terminal_root(&equality_table(terminal_columns)?, partials);
    let slot_point = draw_point(
        batch.slot_log(),
        batch.slot_grind_bits::<T>()?,
        reader,
        transcript,
    )?;
    let value = batch.root_claim(&slot_point, &asserted_roots, terminal_root)?;
    let mut point = columns;
    point.extend(slot_point);
    Ok(Some((ForestClaim { point, value }, tensors)))
}

pub(super) fn bind_leaves<'q, T: FieldTranscript<F128>>(
    batch: Batch<'_>,
    reader: &mut Stream<'_>,
    leaf: ForestClaim,
    tensors: Vec<CoefficientTensor<'q>>,
    transcript: &mut T,
) -> Result<OpenedLeaves<'q>, BitzError> {
    let leaves = reader
        .vector(batch.forest_count())
        .map_err(BitzError::wire)?;
    batch.bind_leaves(transcript, &leaves)?;
    batch.check_leaf_claim(&leaf.point, &leaves, leaf.value)?;
    Ok(OpenedLeaves {
        point: leaf.point,
        values: leaves,
        tensors,
    })
}

fn draw_point<T: FieldTranscript<F128>>(
    dimension: usize,
    bits: u32,
    reader: &mut Stream<'_>,
    transcript: &mut T,
) -> Result<Vec<F128>, BitzError> {
    if dimension == 0 {
        return Ok(Vec::new());
    }
    let nonce = reader
        .nonce(difficulty(bits)?)
        .map_err(BitzError::wire)?
        .map(u64::from);
    transcript.check_public_grind(bits, nonce)?;
    Ok(transcript.challenge_vector(dimension)?)
}
