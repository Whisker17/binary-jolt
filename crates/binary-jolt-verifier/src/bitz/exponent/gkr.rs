//! Product-forest layer reductions in jolt-sumcheck's compressed eq-factored
//! round format.
//!
//! A layer proves `v = sum_z eq(r,z) prod_h V_h(z)`. Nonempty layers use
//! the normalized single-instance driver: each round sends its degree-A
//! cofactor without the constant coefficient and continues from `q(c)`.
//! The terminal claim equals the child product.

use super::{
    batch::{grind_bits, Batch, BatchLayer, ARITY_LOG},
    claims::LeafPoint,
    difficulty, BitzError,
};
use crate::{
    bitz::plan::{Layer, Level, TreeShape},
    chains::{Chains, Tick},
    points::eq,
    proof::stream::Stream,
    transcript::{absorb, Fields128},
};
use binary_jolt_keccak::{Adapter, Challenger, Error as KeccakError, VerificationClaim};
use jolt_field::F128;
use jolt_poly::{eval_round_wire, Point, WireFormat};
use jolt_sumcheck::{
    round_pow_bits, single::visit_single_rounds, BindScalarClaim, RoundSpec, SingleFormat,
    SingleInstance, SumcheckError, VerifierRoundChannel,
};
use jolt_transcript::{grind_bits_for_loss, FieldTranscript, PrivateChannel, SECURITY_BITS};
use std::borrow::Cow;
use std::cell::{RefCell, RefMut};

/// An evaluation claim on a forest's root or one of its layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForestClaim {
    pub point: Vec<F128>,
    pub value: F128,
}

/// Difficulty for the root column draw. The root discrepancy has degree at
/// most `column_log`, and the bottom column draws test parity.
pub fn column_grind_bits<T: FieldTranscript<F128>>(column_log: u8) -> Result<u32, BitzError> {
    grind_bits::<T>(u64::from(column_log))
}

/// Geometry of a forest in the separate-forest experiment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forest {
    shape: TreeShape,
}

pub fn forests(level: Level) -> impl Iterator<Item = Forest> {
    std::iter::once(level.left())
        .chain(level.right())
        .map(Forest::isolated)
}

impl Forest {
    /// A forest that closes just its product relation.
    pub const fn isolated(shape: TreeShape) -> Self {
        Self { shape }
    }

    pub const fn shape(self) -> TreeShape {
        self.shape
    }

    pub fn layers(self) -> impl Iterator<Item = ForestLayer> {
        self.shape
            .layers_top_down()
            .map(|layer| ForestLayer { layer })
    }
}

/// A forest layer uses its sumcheck cofactor degree for grinding. This degree
/// also bounds the loss from any bottom-column parity residual (Lemma 4′).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForestLayer {
    layer: Layer,
}

impl ForestLayer {
    pub const fn geometry(self) -> Layer {
        self.layer
    }

    pub fn round_grind_bits<T: FieldTranscript<F128>>(
        self,
        _round: usize,
    ) -> Result<u32, BitzError> {
        Ok(round_pow_bits::<F128, T>(self.layer.quotient_degree())?)
    }
}

/// Difficulty before the child-selection draw: the multilinear combination
/// of the child values has total degree `arity_log`.
pub fn child_grind_bits<T: FieldTranscript<F128>>(layer: Layer) -> Result<u32, BitzError> {
    grind_bits_for_loss(
        u64::from(layer.arity_log()),
        T::challenge_set(),
        SECURITY_BITS,
    )
    .map_err(|_| BitzError::Grind)
}

/// A layer's normalized instance. A zero-variable layer has no sumcheck;
/// both prover and verifier compare its claim directly with the child product.
pub fn layer_instance(
    layer: Layer,
    point: &[F128],
    input_claim: F128,
) -> Result<Option<SingleInstance<F128>>, BitzError> {
    layer_instance_with_point(
        layer.parent_vars(),
        layer.quotient_degree(),
        Cow::Borrowed(point),
        input_claim,
    )
}

pub(super) fn layer_instance_with_point(
    rounds: usize,
    degree: usize,
    point: Cow<'_, [F128]>,
    input_claim: F128,
) -> Result<Option<SingleInstance<F128>>, BitzError> {
    if point.len() != rounds {
        return Err(BitzError::PointShape);
    }
    if rounds == 0 {
        return Ok(None);
    }
    Ok(Some(SingleInstance {
        input_claim,
        rounds,
        degree,
        format: SingleFormat::EqFactored {
            equality_point: Point::low_to_high(point.into_owned()),
        },
    }))
}

/// `prod_h V_h`: `A - 1` products.
pub fn product(children: &[F128]) -> F128 {
    children
        .iter()
        .copied()
        .reduce(|product, child| product * child)
        .unwrap_or(F128::from_raw(1))
}

/// The child tables' multilinear extension at `selector`, low bit first, by
/// pairwise folding: `A - 1` products.
pub fn combine_children(children: &[F128], selector: &[F128]) -> F128 {
    let mut values = children.to_vec();
    combine_children_in_place(&mut values, selector)
}

fn combine_children_in_place(mut values: &mut [F128], selector: &[F128]) -> F128 {
    for &coordinate in selector {
        let pairs = values.len() / 2;
        for index in 0..pairs {
            // Iteration i copies children 2i and 2i+1 before writing slot i.
            // Every later source pair starts beyond slot i. Any traversal
            // change must preserve this invariant.
            let pair = values.as_chunks::<2>().0.get(index).copied();
            if let (Some([low, high]), Some(output)) = (pair, values.get_mut(index)) {
                *output = low + coordinate * (low + high);
            }
        }
        values = values.split_at_mut(pairs).0;
    }
    values.first().copied().unwrap_or_default()
}

/// The child point of a layer: `(j*, selector, z*)`, since child h of node
/// `(z, j)` is node `(A z + h, j)` and the column coordinates come first.
pub fn child_point(parent: &[F128], column_log: usize, selector: &[F128]) -> Vec<F128> {
    let (columns, rows) = parent.split_at(column_log.min(parent.len()));
    columns
        .iter()
        .chain(selector)
        .chain(rows)
        .copied()
        .collect()
}

/// Splits a leaf point of the forest's column-low order into the bit table's
/// row and column coordinates.
pub fn leaf_point(point: &[F128], column_log: usize) -> LeafPoint {
    let (columns, rows) = point.split_at(column_log.min(point.len()));
    LeafPoint {
        rows: rows.to_vec(),
        columns: columns.to_vec(),
    }
}

/// Verify a proof holding one isolated forest, for benchmarks and the arity comparison.
#[cfg(feature = "test-utils")]
pub fn verify_forest_proof<T: FieldTranscript<F128>>(
    shape: TreeShape,
    root: ForestClaim,
    proof: &[u8],
    transcript: &mut T,
) -> Result<(LeafPoint, F128), BitzError> {
    let mut reader = Stream::new(proof, 0);
    let leaf = verify_isolated_forest(Forest::isolated(shape), root, &mut reader, transcript)?;
    reader.finish().map_err(BitzError::wire)?;
    Ok(leaf)
}

#[cfg(feature = "test-utils")]
fn verify_isolated_forest<T: FieldTranscript<F128>>(
    forest: Forest,
    root: ForestClaim,
    reader: &mut Stream<'_>,
    transcript: &mut T,
) -> Result<(LeafPoint, F128), BitzError> {
    let column_log = usize::from(forest.shape().column_log());
    let mut root = root;
    let mut scratch = Vec::new();
    for (layer_index, boundary) in forest.layers().enumerate() {
        let layer = boundary.geometry();
        let instance = layer_instance_with_point(
            layer.parent_vars(),
            layer.quotient_degree(),
            Cow::Owned(root.point),
            root.value,
        )?;
        let channel = LayerVerifier::new(reader, transcript, &mut scratch, |round| {
            boundary.round_grind_bits::<T>(round)
        });
        root = channel.verify(
            instance,
            root.value,
            layer_index,
            layer.arity_log() as usize,
            child_grind_bits::<T>(layer)?,
            column_log,
        )?;
    }
    Ok((leaf_point(&root.point, column_log), root.value))
}

/// Reduce the batched root to one evaluation of the padded leaf table.
pub(in crate::bitz) fn verify_forest<T: FieldTranscript<F128>>(
    batch: Batch<'_>,
    mut root: ForestClaim,
    reader: &mut Stream<'_>,
    transcript: &mut T,
) -> Result<ForestClaim, BitzError> {
    let mut scratch = Vec::new();
    for layer in batch.layers() {
        root = verify_layer(batch, layer, root, reader, transcript, &mut scratch)?;
    }
    Ok(root)
}

fn verify_layer<T: FieldTranscript<F128>>(
    batch: Batch<'_>,
    layer: BatchLayer,
    root: ForestClaim,
    reader: &mut Stream<'_>,
    transcript: &mut T,
    scratch: &mut Vec<F128>,
) -> Result<ForestClaim, BitzError> {
    let instance = layer.instance(&root.point, root.value)?;
    LayerVerifier::new(reader, transcript, scratch, |round| {
        layer.round_grind_bits::<T>(round)
    })
    .verify(
        instance,
        root.value,
        layer.index(),
        ARITY_LOG,
        layer.child_grind_bits::<T>()?,
        batch.column_log(),
    )
}

pub(in crate::bitz) fn borrow_cursor<'a, 'wire>(
    cursor: &'a RefCell<&mut Stream<'wire>>,
) -> Result<RefMut<'a, Stream<'wire>>, BitzError> {
    let stream = cursor.try_borrow_mut().map_err(|_| BitzError::PointShape)?;
    Ok(RefMut::map(stream, |stream| &mut **stream))
}

pub(in crate::bitz) fn verify_chains<'p, T: FieldTranscript<F128>>(
    batch: Batch<'_>,
    plan: Chains<'_>,
    mut root: ForestClaim,
    bitz: &RefCell<&mut Stream<'_>>,
    adapter: &mut Adapter<'_, T>,
    mut keccak: VerificationClaim<'p>,
    ticks: Option<&[u8]>,
) -> Result<(ForestClaim, VerificationClaim<'p>), BitzError> {
    let mut shared = ticks.map(|bytes| Stream::new(bytes, 0));
    let mut scratch = Vec::new();
    for tick in plan.ticks() {
        match (tick.bitz, tick.keccak) {
            (Some(layer), Some(_)) => {
                root = tick.verify(
                    batch,
                    layer,
                    root,
                    bitz,
                    adapter,
                    &mut keccak,
                    shared.as_mut(),
                    &mut scratch,
                )?;
            }
            (Some(layer), None) => {
                root = verify_layer(
                    batch,
                    layer,
                    root,
                    &mut *borrow_cursor(bitz)?,
                    adapter.transcript(),
                    &mut scratch,
                )?;
            }
            (None, Some(_)) => {
                let claim = keccak.verify_layer(adapter);
                adapter.check_error()?;
                keccak = claim.map_err(KeccakError::Verify)?;
            }
            (None, None) => return Err(BitzError::PointShape),
        }
    }
    if let Some(shared) = shared {
        shared.finish().map_err(BitzError::wire)?;
    }
    Ok((root, keccak))
}

impl Tick {
    #[expect(
        clippy::too_many_arguments,
        reason = "one tick uses both chains' readers and mutable state"
    )]
    fn verify<T: FieldTranscript<F128>>(
        self,
        batch: Batch<'_>,
        layer: BatchLayer,
        root: ForestClaim,
        bitz: &RefCell<&mut Stream<'_>>,
        adapter: &mut Adapter<'_, T>,
        keccak: &mut VerificationClaim<'_>,
        shared: Option<&mut Stream<'_>>,
        scratch: &mut Vec<F128>,
    ) -> Result<ForestClaim, BitzError> {
        if root.point.len() != layer.parent_vars() {
            return Err(BitzError::PointShape);
        }
        let lone_grind = |round| layer.round_grind_bits::<T>(round);
        LayerVerifier::new(
            &mut *borrow_cursor(bitz)?,
            adapter.transcript(),
            scratch,
            lone_grind,
        )
        .bind_input_claim(&root.value)?;
        let prologue = keccak.layer_prologue(adapter);
        adapter.check_error()?;
        let (mu, kappa, product_value) = prologue.map_err(KeccakError::Verify)?;
        let alpha_b = adapter.sample();
        let alpha_k = adapter.sample();
        adapter.check_error()?;
        let prelude = self.prelude([root.value, product_value], [alpha_b, alpha_k])?;
        let grind = |round| {
            let (_, bits) = self
                .shared_rounds::<T>()
                .nth(round)
                .ok_or(BitzError::PointShape)??;
            Ok(bits)
        };
        let mut point = Vec::with_capacity(prelude.max_num_vars);
        let mut value = prelude.claimed_sum;
        let mut verify_rounds = |stream: &mut Stream<'_>| {
            let mut rounds = LayerVerifier::new(stream, adapter.transcript(), scratch, grind);
            for (round, degree) in self.shared_degrees().enumerate() {
                rounds.verify_round(
                    round,
                    RoundSpec {
                        width: degree,
                        degree,
                    },
                    |wire, (), challenge| {
                        value = eval_round_wire(WireFormat::Compressed, &wire, value, challenge);
                        point.push(challenge);
                        Ok(())
                    },
                )?;
            }
            Ok::<_, BitzError>(())
        };
        match shared {
            Some(shared) => verify_rounds(shared)?,
            None => verify_rounds(&mut *borrow_cursor(bitz)?)?,
        }

        let children = LayerVerifier::new(
            &mut *borrow_cursor(bitz)?,
            adapter.transcript(),
            scratch,
            lone_grind,
        )
        .absorb_children(ARITY_LOG)?;
        let terminals = keccak
            .layer_terminals(adapter)
            .map_err(KeccakError::Verify)?;
        adapter.check_error()?;
        let bitz_point = point
            .get(..layer.parent_vars())
            .ok_or(BitzError::PointShape)?;
        let keccak_point = point
            .get(..self.keccak_rounds())
            .ok_or(BitzError::PointShape)?;
        let (pack_point, local) = keccak_point
            .split_at_checked(keccak.pack_segment_point().len())
            .ok_or(BitzError::PointShape)?;
        let local = local.try_into().map_err(|_| BitzError::PointShape)?;
        let (term, lanes, bit_point) = keccak
            .layer_term(kappa, terminals, local)
            .map_err(KeccakError::Verify)?;
        let bitz_term =
            prelude.member_output_scale(0, &point)? * eq(&root.point, bitz_point)? * children;
        let keccak_term = prelude.member_output_scale(1, &point)?
            * eq(keccak.pack_segment_point(), pack_point)?
            * term;
        if value != alpha_b * bitz_term + alpha_k * keccak_term {
            return Err(BitzError::TickProduct {
                layer: layer.index(),
            });
        }

        let next = LayerVerifier::new(
            &mut *borrow_cursor(bitz)?,
            adapter.transcript(),
            scratch,
            lone_grind,
        )
        .draw_child(
            bitz_point,
            ARITY_LOG,
            layer.child_grind_bits::<T>()?,
            batch.column_log(),
        )?;
        keccak
            .set_pack_segment_point(pack_point)
            .map_err(KeccakError::Verify)?;
        keccak.layer_draw(adapter, mu, terminals, &lanes, bit_point);
        adapter.check_error()?;
        Ok(next)
    }
}

struct LayerVerifier<'a, 'proof, T, R> {
    round_grind_bits: R,
    reader: &'a mut Stream<'proof>,
    transcript: &'a mut T,
    scratch: &'a mut Vec<F128>,
}

impl<'a, 'proof, T, R> LayerVerifier<'a, 'proof, T, R>
where
    T: FieldTranscript<F128>,
    R: Fn(usize) -> Result<u32, BitzError>,
{
    fn new(
        reader: &'a mut Stream<'proof>,
        transcript: &'a mut T,
        scratch: &'a mut Vec<F128>,
        round_grind_bits: R,
    ) -> Self {
        Self {
            round_grind_bits,
            reader,
            transcript,
            scratch,
        }
    }

    fn verify(
        mut self,
        instance: Option<SingleInstance<F128>>,
        claim: F128,
        layer: usize,
        arity_log: usize,
        bits: u32,
        column_log: usize,
    ) -> Result<ForestClaim, BitzError> {
        let (bound, value) = match instance {
            Some(instance) => {
                self.bind_input_claim(&instance.input_claim)?;
                self.verify_rounds(&instance)?
            }
            None => (Vec::new(), claim),
        };
        if value != self.absorb_children(arity_log)? {
            return Err(BitzError::LayerProduct { layer });
        }
        self.draw_child(&bound, arity_log, bits, column_log)
    }

    fn verify_rounds(
        &mut self,
        instance: &SingleInstance<F128>,
    ) -> Result<(Vec<F128>, F128), BitzError> {
        let shape = instance.shape()?;
        let SingleFormat::EqFactored { equality_point } = &instance.format else {
            return Err(BitzError::PointShape);
        };
        let mut coordinates = equality_point.as_slice().iter().copied();
        let mut bound = Vec::with_capacity(instance.rounds);
        let mut value = instance.input_claim;
        visit_single_rounds(shape, self, |_, wire, (), challenge| {
            let tau = coordinates.next().ok_or(BitzError::PointShape)?;
            value = eval_round_wire(WireFormat::EqFactored { tau }, &wire, value, challenge);
            bound.push(challenge);
            Ok(())
        })?;
        Ok((bound, value))
    }

    fn absorb_children(&mut self, arity_log: usize) -> Result<F128, BitzError> {
        let arity = 1 << arity_log;
        let (bytes, _) = self.reader.round(arity, None).map_err(BitzError::wire)?;
        self.scratch.clear();
        self.scratch.extend(bytes.lanes().map(F128::from_raw));
        absorb(self.transcript, &Fields128::new(self.scratch, arity)?);
        Ok(product(self.scratch))
    }

    fn draw_child(
        &mut self,
        bound: &[F128],
        arity_log: usize,
        bits: u32,
        column_log: usize,
    ) -> Result<ForestClaim, BitzError> {
        let nonce = self
            .reader
            .nonce(difficulty(bits)?)
            .map_err(BitzError::wire)?
            .map(u64::from);
        self.transcript.check_public_grind(bits, nonce)?;
        let selector = self.transcript.challenge_vector(arity_log)?;
        Ok(ForestClaim {
            point: child_point(bound, column_log, &selector),
            value: combine_children_in_place(self.scratch, &selector),
        })
    }
}

impl<T, R> VerifierRoundChannel<F128> for LayerVerifier<'_, '_, T, R>
where
    T: FieldTranscript<F128>,
    R: Fn(usize) -> Result<u32, BitzError>,
{
    type Error = BitzError;
    type Slots = ();

    fn verify_round<Output>(
        &mut self,
        round: usize,
        spec: RoundSpec,
        visit: impl FnOnce(Cow<'_, [F128]>, (), F128) -> Result<Output, BitzError>,
    ) -> Result<Output, BitzError> {
        let bits = (self.round_grind_bits)(round)?;
        let (bytes, nonce) = self
            .reader
            .round(spec.width, difficulty(bits)?)
            .map_err(BitzError::wire)?;
        self.scratch.clear();
        self.scratch.extend(bytes.lanes().map(F128::from_raw));
        let wire = self.scratch.as_slice();
        let nonce = nonce.map(u64::from);
        self.transcript.append_private(wire);
        self.transcript
            .check_public_grind(bits, nonce)
            .map_err(|_| SumcheckError::ProofOfWorkRejected { round })?;
        let challenge = self.transcript.challenge().map_err(SumcheckError::from)?;
        visit(Cow::Borrowed(wire), (), challenge)
    }
}

impl<T, R> BindScalarClaim<F128> for LayerVerifier<'_, '_, T, R>
where
    T: FieldTranscript<F128>,
    R: Fn(usize) -> Result<u32, BitzError>,
{
    fn bind_input_claim(&mut self, claim: &F128) -> Result<(), BitzError> {
        crate::transcript::bind_derived_clear_hook(self.transcript, claim);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{verify_forest, verify_layer, Batch, Chains, ForestClaim, Stream, F128};
    use crate::{
        bitz::{
            exponent::{batch::ARITY, proof::ProofWriter},
            plan::{BitzVersion, Levels},
        },
        transcript::{absorb, BinaryJoltTranscript, Fields128},
    };
    use jolt_transcript::{
        protocol_tag, session_id, FieldTranscript, KeepChallenges, PrivateChannel,
        ProverTranscript, ScriptedTranscript,
    };

    use std::error::Error;

    // keep: (d) The lone BitZ tick consumes the standalone layer wire and leaves the same state.
    #[test]
    fn lone_bitz_tick_matches_the_standalone_layer() -> Result<(), Box<dyn Error>> {
        let levels = Levels::checked(3, &[2], &BitzVersion::DEFAULT)?;
        let batch = Batch::new(&levels);
        let tick = Chains::new(Some(&levels), None)
            .ticks()
            .next()
            .ok_or("layer")?;
        let layer = tick.bitz.ok_or("BitZ step")?;
        let initial = ScriptedTranscript::<BinaryJoltTranscript, F128, _>::from_native_session(
            &session_id(),
            &protocol_tag(b"bitz-lone-tick"),
            KeepChallenges,
        );
        let root = ForestClaim {
            point: vec![F128::from_raw(19)],
            value: F128::default(),
        };
        let mut prover = initial.fork();
        let mut writer = ProofWriter::default();
        crate::transcript::bind_derived_clear_hook(&mut prover, &root.value);
        let round = [F128::default(); ARITY];
        writer.values(&round);
        prover.append_private(&round);
        let bits = layer.round_grind_bits::<BinaryJoltTranscript>(0)?;
        writer.nonce(bits, prover.public_grind(bits)?)?;
        let _round_challenge: F128 = prover.challenge()?;
        writer.values(&round);
        absorb(&mut prover, &Fields128::new(&round, ARITY)?);
        let bits = layer.child_grind_bits::<BinaryJoltTranscript>()?;
        writer.nonce(bits, prover.public_grind(bits)?)?;
        let wire = writer.finish();
        let run = |standalone| -> Result<_, Box<dyn Error>> {
            let mut verifier = initial.fork();
            let mut reader = Stream::new(&wire, 0);
            let claim = if standalone {
                verify_forest(batch, root.clone(), &mut reader, &mut verifier)?
            } else {
                verify_layer(
                    batch,
                    layer,
                    root.clone(),
                    &mut reader,
                    &mut verifier,
                    &mut Vec::new(),
                )?
            };
            reader.finish()?;
            let next: F128 = verifier.challenge()?;
            Ok((
                claim,
                verifier.events().to_vec(),
                verifier.grinds().to_vec(),
                next,
            ))
        };
        let standalone = run(true)?;
        let lone = run(false)?;
        if standalone != lone {
            return Err(format!(
                "standalone replay {standalone:?} differs from lone tick {lone:?}"
            )
            .into());
        }
        Ok(())
    }
}
