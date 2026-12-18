#[cfg(not(target_os = "zkvm"))]
use super::wire::TickRecorder;
use super::{BitzProof, BitzProveError, BitzWitness, ExponentProver, Messages, Output};
#[cfg(not(target_os = "zkvm"))]
use crate::{
    bitz::front::error,
    error::BinaryJoltProverError,
    stages::link::keccak::{
        framework::KeccakChain,
        port_link::{CpuClaim, CpuShards},
    },
};
use binary_jolt_kernels::product_tree::{
    BatchedChildren, BatchedForest, BatchedForestLayers, BatchedLayer, BatchedTreeLayer, BitLeaves,
    CpuForestLayers, ProductTreeError,
};
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_verifier::{
    bitz::{
        exponent::{
            batch::{Batch, ARITY, ARITY_LOG},
            bind_terminal_partials,
            gkr::{child_point, combine_children, product, ForestClaim},
            proof::ProofWriter,
            terminal_root, BitzError, PublicInput,
        },
        generator::{partial_bases, RowBases},
        plan::TreeShape,
        tensor::CoefficientTensor,
    },
    chains::Chains,
    transcript::{absorb, Fields128},
};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::{chains::Tick, grinding::VectorProver, transcript::PreparedTranscript};
#[cfg(not(target_os = "zkvm"))]
use jolt_field::One;
use jolt_field::{Field, F128};
#[cfg(not(target_os = "zkvm"))]
use jolt_poly::gruen_mul_linear;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{prove_single_with, ProveRounds, SingleInstance};
#[cfg(not(target_os = "zkvm"))]
use jolt_sumcheck::{
    prover::{prove_batch, SequentialRounds},
    SumcheckError, SumcheckRecorder,
};
#[cfg(all(test, feature = "test-utils", not(target_os = "zkvm")))]
use jolt_transcript::PrivateChannel;
use jolt_transcript::{FieldTranscript, ProverTranscript};

#[cfg(all(test, feature = "test-utils", not(target_os = "zkvm")))]
mod layer_tests;
#[cfg(all(test, feature = "test-utils", not(target_os = "zkvm")))]
mod tests;

pub(super) fn prove<T: FieldTranscript<F128> + ProverTranscript>(
    input: &PublicInput<'_, '_>,
    witness: &BitzWitness<'_>,
    transcript: &mut T,
    output: Option<&mut Output>,
) -> Result<BitzProof, BitzProveError> {
    let rows = if input.levels.is_empty() {
        Vec::new()
    } else {
        row_bases(input, &input.level_tensors()?)
    };
    prove_with_forests(
        input,
        witness.terminal_partials(),
        &rows,
        (transcript, output),
        |requests, padded_rows, columns| cpu_forests(witness, requests, padded_rows, columns),
    )
}

fn cpu_forests<'w>(
    witness: &'w BitzWitness<'_>,
    requests: Vec<ForestRequest<'w>>,
    padded_rows: usize,
    columns: &[F128],
) -> Result<Vec<BatchedForest<CpuForestLayers<'w>>>, BitzProveError> {
    let mut previous = None;
    let mut weights = Vec::new();
    requests
        .into_iter()
        .map(|request| {
            let _span = tracing::info_span!(
                "bitz.exponent_level",
                level = request.level,
                variables = request.shape.column_log()
            )
            .entered();
            if previous != Some(request.level) {
                weights = root_weights(columns, request.shape)?;
                previous = Some(request.level);
            }
            let table = witness
                .live_table(request.index)
                .ok_or(BitzProveError::Table {
                    level: request.index,
                })?;
            let leaves = BitLeaves::new(
                table,
                request.bases,
                u32::from(request.shape.row_log()),
                u32::from(request.shape.column_log()),
            )?;
            Ok(BatchedForest::new(
                leaves,
                &request.shape.arity_logs_bottom_up(),
                &weights,
                padded_rows,
            )?)
        })
        .collect()
}

#[cfg(not(target_os = "zkvm"))]
pub(crate) fn prove_ticked<T: PreparedTranscript, R>(
    input: &PublicInput<'_, '_>,
    witness: &BitzWitness<'_>,
    (chain, vectors): (&mut KeccakChain<'_>, &mut VectorProver),
    transcript: &mut T,
    mut output: Option<&mut Output>,
    finish: impl FnOnce(BitzProof, &mut T, Option<&mut Output>) -> Result<R, BinaryJoltProverError>,
) -> Result<R, BinaryJoltProverError> {
    let rows = row_bases(input, &input.level_tensors().map_err(error)?);
    let partials = witness.terminal_partials();
    #[cfg(all(test, feature = "test-utils"))]
    tests::observe(|trace| trace.seed(transcript, vectors));
    let head = forest_head(
        input,
        partials,
        &rows,
        (transcript, output.as_deref_mut()),
        |requests, padded, columns| cpu_forests(witness, requests, padded, columns),
    )
    .map_err(error)?
    .ok_or_else(|| error(BitzError::PointShape))?;
    #[cfg(all(test, feature = "test-utils"))]
    tests::observe(|trace| trace.head = Some(head.2.clone()));
    chain.prove_ticked(
        (transcript, vectors),
        output,
        CpuShards,
        |transcript, plan, keccak, ticks, _| {
            let proof = prove_layers(
                input,
                partials,
                &rows,
                head,
                plan,
                (transcript, None),
                Some((keccak, ticks)),
            )
            .map_err(error)?;
            #[cfg(all(test, feature = "test-utils"))]
            tests::observe(|trace| trace.leaves(transcript, &proof));
            finish(proof, transcript, keccak.wire())
        },
    )
}

pub(super) fn row_bases<'q>(
    input: &PublicInput<'_, 'q>,
    tensors: &[CoefficientTensor<'q>],
) -> Vec<RowBases> {
    input
        .levels
        .as_slice()
        .iter()
        .zip(tensors)
        .zip(input.row_sources())
        .map(|((level, tensor), source)| {
            RowBases::new(&input.prime, tensor, usize::from(level.r()), source)
        })
        .collect()
}

pub(super) struct ForestRequest<'a> {
    pub(super) index: usize,
    pub(super) level: usize,
    pub(super) shape: TreeShape,
    pub(super) bases: &'a [F128],
}

pub(super) fn prove_with_forests<'r, T, F>(
    input: &PublicInput<'_, '_>,
    partials: &[u128],
    rows: &'r [RowBases],
    (transcript, mut output): (&mut T, Option<&mut Output>),
    make_forests: impl FnOnce(
        Vec<ForestRequest<'r>>,
        usize,
        &[F128],
    ) -> Result<Vec<BatchedForest<F>>, BitzProveError>,
) -> Result<BitzProof, BitzProveError>
where
    T: FieldTranscript<F128> + ProverTranscript,
    F: BatchedForestLayers,
    BitzProveError: From<<F::Layer as BatchedTreeLayer>::Error>,
{
    let Some(head) = forest_head(
        input,
        partials,
        rows,
        (transcript, output.as_deref_mut()),
        make_forests,
    )?
    else {
        return Ok(BitzProof {
            bytes: Vec::new(),
            claims: Vec::new(),
        });
    };
    let plan = Chains::new(Some(input.levels), None);
    prove_layers(
        input,
        partials,
        rows,
        head,
        plan,
        (transcript, output),
        #[cfg(not(target_os = "zkvm"))]
        None,
    )
}

type ForestHead<F> = (ProofWriter, Vec<BatchedForest<F>>, ForestClaim);

fn forest_head<'r, T, F>(
    input: &PublicInput<'_, '_>,
    partials: &[u128],
    rows: &'r [RowBases],
    (transcript, mut output): (&mut T, Option<&mut Output>),
    make_forests: impl FnOnce(
        Vec<ForestRequest<'r>>,
        usize,
        &[F128],
    ) -> Result<Vec<BatchedForest<F>>, BitzProveError>,
) -> Result<Option<ForestHead<F>>, BitzProveError>
where
    T: FieldTranscript<F128> + ProverTranscript,
    F: BatchedForestLayers,
{
    let Some(terminal) = input.levels.terminal() else {
        return Ok(None);
    };
    let batch = Batch::new(input.levels);
    if let Some(out) = output.as_deref_mut() {
        for value in partials {
            out.append("bitz.partial", "u128", &value.to_le_bytes());
        }
    }
    bind_terminal_partials(transcript, partials).map_err(BitzError::from)?;
    let mut component = ProofWriter::default();
    let mut writer = Messages::new(&mut component, output);
    let columns = draw_point(
        batch.column_log(),
        batch.root_grind_bits::<T>()?,
        &mut writer,
        transcript,
    )?;
    let mut roots = Vec::with_capacity(batch.asserted_root_count());
    let mut requests = Vec::with_capacity(batch.forest_count());
    for (index, (level, row_bases)) in input.levels.as_slice().iter().zip(rows).enumerate() {
        requests.push(ForestRequest {
            index,
            level: index,
            shape: level.left(),
            bases: &row_bases.bases,
        });
        if let Some(right) = level.right() {
            requests.push(ForestRequest {
                index: index + 1,
                level: index,
                shape: right,
                bases: partial_bases(),
            });
        }
    }
    let forests = make_forests(requests, batch.row_log(), &columns)?;
    if forests.len() != batch.forest_count() {
        return Err(BitzError::LayerProduct { layer: 0 }.into());
    }
    for [left, right] in forests.as_chunks::<2>().0 {
        let root = left.claim();
        if right.claim() != root {
            return Err(BitzError::LayerProduct { layer: 0 }.into());
        }
        roots.push(root);
    }
    let terminal_root = terminal_root(&root_weights(&columns, terminal.left())?, partials);
    if forests
        .last()
        .is_none_or(|forest| forest.claim() != terminal_root)
    {
        return Err(BitzError::LayerProduct { layer: 0 }.into());
    }
    writer.fields("bitz.roots", &roots);
    batch.bind_roots(transcript, &roots)?;
    let slot_point = draw_point(
        batch.slot_log(),
        batch.slot_grind_bits::<T>()?,
        &mut writer,
        transcript,
    )?;
    let value = batch.root_claim(&slot_point, &roots, terminal_root)?;
    let mut point = columns;
    point.extend(slot_point);
    Ok(Some((component, forests, ForestClaim { point, value })))
}

fn prove_layers<T, F>(
    input: &PublicInput<'_, '_>,
    partials: &[u128],
    rows: &[RowBases],
    (
        mut writer,
        mut forests,
        ForestClaim {
            mut point,
            value: mut claim,
        },
    ): ForestHead<F>,
    plan: Chains<'_>,
    (transcript, mut output): (&mut T, Option<&mut Output>),
    #[cfg(not(target_os = "zkvm"))] mut keccak: Option<(
        &mut CpuClaim<'_, '_, '_>,
        &mut ProofWriter,
    )>,
) -> Result<BitzProof, BitzProveError>
where
    T: FieldTranscript<F128> + ProverTranscript,
    F: BatchedForestLayers,
    BitzProveError: From<<F::Layer as BatchedTreeLayer>::Error>,
{
    let batch = Batch::new(input.levels);
    let mut replies = None;
    for tick in plan.ticks() {
        #[cfg(not(target_os = "zkvm"))]
        if tick.bitz.is_none() && tick.keccak.is_some() {
            let (keccak, _) = keccak.as_mut().ok_or(BitzError::PointShape)?;
            keccak
                .prove_layer(transcript)
                .map_err(binary_jolt_keccak::cpu_error)
                .map_err(BitzError::from)?;
            continue;
        }
        let layer = tick.bitz.ok_or(BitzError::PointShape)?;
        let _span = tracing::info_span!(
            "bitz.exponent_layer",
            layer = layer.index(),
            variables = point.len()
        )
        .entered();
        let mut prover = BatchedLayer::new(
            &mut forests,
            &point,
            batch.column_log(),
            layer.parent_rows(),
            batch.row_log() - layer.child_rows(),
            replies.take(),
        )?;
        #[cfg(not(target_os = "zkvm"))]
        let shared = keccak
            .as_mut()
            .filter(|_| tick.keccak.is_some())
            .map(|(keccak, ticks)| {
                prove_tick(tick, &mut prover, &point, claim, keccak, ticks, transcript)
            })
            .transpose()?;
        #[cfg(target_os = "zkvm")]
        let shared = None;
        let mut messages = Messages::new(
            &mut writer,
            layer_output(
                &mut output,
                #[cfg(not(target_os = "zkvm"))]
                &mut keccak,
            ),
        );
        let (bound, output_claim) = if let Some(bound) = shared {
            (bound, None)
        } else {
            let instance = layer.instance(&point, claim)?;
            let (point, value) = prove_layer(
                &mut prover,
                instance.as_ref(),
                claim,
                &mut messages,
                transcript,
                |round| layer.round_grind_bits::<T>(round),
            )?;
            (point, Some(value))
        };
        let (children, next) = prover.finish()?;
        replies = Some(next);
        if output_claim.is_some_and(|value| value != product(&children.combined)) {
            return Err(BitzError::LayerProduct {
                layer: layer.index(),
            }
            .into());
        }
        absorb_children(&children, &mut messages, transcript)?;
        #[cfg(not(target_os = "zkvm"))]
        if let Some((keccak, _)) = keccak.as_mut().filter(|_| tick.keccak.is_some()) {
            keccak
                .tick_terminals(transcript)
                .map_err(binary_jolt_keccak::cpu_error)
                .map_err(BitzError::from)?;
        }
        let selector = draw_child(
            &mut forests,
            &children,
            layer.child_grind_bits::<T>()?,
            &mut Messages::new(
                &mut writer,
                layer_output(
                    &mut output,
                    #[cfg(not(target_os = "zkvm"))]
                    &mut keccak,
                ),
            ),
            transcript,
        )?;
        #[cfg(not(target_os = "zkvm"))]
        if let Some((keccak, _)) = keccak.as_mut().filter(|_| tick.keccak.is_some()) {
            keccak
                .tick_beta(transcript)
                .map_err(binary_jolt_keccak::cpu_error)
                .map_err(BitzError::from)?;
        }
        claim = combine_children(&children.combined, &selector);
        point = child_point(&bound, batch.column_log(), &selector);
    }
    let leaves = forests.iter().map(BatchedForest::claim).collect::<Vec<_>>();
    batch.check_leaf_claim(&point, &leaves, claim)?;
    Messages::new(
        &mut writer,
        layer_output(
            &mut output,
            #[cfg(not(target_os = "zkvm"))]
            &mut keccak,
        ),
    )
    .fields("bitz.leaves", &leaves);
    batch.bind_leaves(transcript, &leaves)?;
    let claims = batch.bit_claims(&point, &leaves, partials, rows)?;
    Ok(BitzProof {
        bytes: writer.finish(),
        claims,
    })
}

fn layer_output<'a>(
    output: &'a mut Option<&mut Output>,
    #[cfg(not(target_os = "zkvm"))] keccak: &'a mut Option<(
        &mut CpuClaim<'_, '_, '_>,
        &mut ProofWriter,
    )>,
) -> Option<&'a mut Output> {
    #[cfg(not(target_os = "zkvm"))]
    if let Some((claim, _)) = keccak {
        return claim.wire();
    }
    output.as_deref_mut()
}

fn prove_layer<T, L>(
    prover: &mut BatchedLayer<'_, L>,
    instance: Option<&SingleInstance<F128>>,
    claim: F128,
    writer: &mut Messages<'_>,
    transcript: &mut T,
    grind: impl Fn(usize) -> Result<u32, BitzError>,
) -> Result<(Vec<F128>, F128), BitzProveError>
where
    T: FieldTranscript<F128> + ProverTranscript,
    L: BatchedTreeLayer,
    BitzProveError: From<L::Error>,
{
    let Some(instance) = instance else {
        return Ok((Vec::new(), claim));
    };
    let mut kernel = BatchRounds {
        prover,
        rounds: instance.rounds,
        #[cfg(not(target_os = "zkvm"))]
        equality: None,
    };
    let mut channel = ExponentProver {
        writer: writer.borrow(),
        transcript,
        grind,
    };
    let reduced = prove_single_with(&mut kernel, instance, &mut channel)?;
    Ok((reduced.challenges, reduced.output_claim))
}

#[cfg(not(target_os = "zkvm"))]
fn prove_tick<T, L>(
    tick: Tick,
    prover: &mut BatchedLayer<'_, L>,
    point: &[F128],
    claim: F128,
    keccak: &mut CpuClaim<'_, '_, '_>,
    writer: &mut ProofWriter,
    transcript: &mut T,
) -> Result<Vec<F128>, BitzProveError>
where
    T: FieldTranscript<F128> + ProverTranscript,
    L: BatchedTreeLayer,
    BitzProveError: From<L::Error>,
{
    binary_jolt_verifier::transcript::bind_derived_clear_hook(transcript, &claim);
    let (product_value, coefficients) = keccak
        .tick_prologue(transcript)
        .map_err(binary_jolt_keccak::cpu_error)
        .map_err(BitzError::from)?;
    let prelude = tick.prelude([claim, product_value], coefficients)?;
    #[cfg(all(test, feature = "test-utils"))]
    tests::observe(|trace| trace.begin(point, [claim, product_value], coefficients));
    let mut bitz = BatchRounds {
        prover,
        rounds: point.len(),
        equality: Some((point, F128::one(), UnivariatePoly::new(Vec::new()))),
    };
    let proved = keccak.joint_rounds(|keccak, out| {
        let mut member = BatchRounds {
            prover: keccak,
            rounds: tick.keccak_rounds(),
            equality: None,
        };
        let mut recorder = TickRecorder::new(Messages::new(writer, out));
        let proved = prove_batch(
            &prelude,
            &mut [&mut bitz, &mut member],
            &mut SequentialRounds,
            &mut recorder,
            transcript,
        )?;
        let _ = recorder.finish(&[], transcript)?;
        Ok::<_, BitzProveError>(proved)
    })?;
    #[cfg(all(test, feature = "test-utils"))]
    tests::observe(|trace| {
        trace.end(
            &proved.challenges,
            &proved.member_claims,
            proved.final_claim,
        );
    });
    let mut point_bound = proved.challenges;
    point_bound.truncate(point.len());
    Ok(point_bound)
}

fn absorb_children<T: FieldTranscript<F128>>(
    children: &BatchedChildren,
    writer: &mut Messages<'_>,
    transcript: &mut T,
) -> Result<(), BitzError> {
    writer.fields("bitz.children", &children.combined);
    absorb(transcript, &Fields128::new(&children.combined, ARITY)?);
    Ok(())
}

fn draw_child<T: FieldTranscript<F128> + ProverTranscript, F: BatchedForestLayers>(
    forests: &mut [BatchedForest<F>],
    children: &BatchedChildren,
    bits: u32,
    writer: &mut Messages<'_>,
    transcript: &mut T,
) -> Result<Vec<F128>, BitzProveError> {
    let selector = draw_point(ARITY_LOG, bits, writer, transcript)?;
    for (forest, native) in forests.iter_mut().zip(children.native()) {
        let local_selector = selector
            .get(..native.len().ilog2() as usize)
            .ok_or(BitzError::PointShape)?;
        forest.set_claim(combine_children(native, local_selector));
    }
    Ok(selector)
}

fn root_weights(columns: &[F128], shape: TreeShape) -> Result<Vec<F128>, BitzError> {
    let point = columns
        .get(..usize::from(shape.column_log()))
        .ok_or(BitzError::PointShape)?;
    if point.len() <= 12 {
        return Ok(eq_table(point, None));
    }
    let mut weights = F128::zeroed_vec(1 << point.len());
    expand_weights(&mut weights, point, F128::from_raw(1));
    Ok(weights)
}

fn expand_weights(weights: &mut [F128], point: &[F128], seed: F128) {
    if point.len() > 11 {
        let (low, high) = weights.split_at_mut(weights.len() / 2);
        let top = point.len() - 1;
        let one = seed * point[top];
        let _ = rayon::join(
            || expand_weights(low, &point[..top], seed + one),
            || expand_weights(high, &point[..top], one),
        );
        return;
    }
    // Each fresh high half is zero. The field's SIMD butterfly takes
    // (0, w) to (r w, (1 + r) w) in high, low order.
    weights[0] = seed;
    for (bit, &coordinate) in point.iter().enumerate() {
        let (low, high) = weights.split_at_mut(1 << bit);
        F128::butterfly_assign(high, low, coordinate);
    }
}

// keep: (c) Tile boundaries must preserve low-bit-first equality weights.
#[test]
fn tiled_weights_match_equality_table() {
    let mut point = (2..17).map(F128::from_raw).collect::<Vec<_>>();
    point[12] = F128::from_raw(1 << 127);
    let mut weights = F128::zeroed_vec(1 << point.len());
    expand_weights(&mut weights, &point, F128::from_raw(1));
    assert_eq!(weights, eq_table(&point, None));
}

fn draw_point<T: FieldTranscript<F128> + ProverTranscript>(
    coordinates: usize,
    bits: u32,
    writer: &mut Messages<'_>,
    transcript: &mut T,
) -> Result<Vec<F128>, BitzProveError> {
    if coordinates == 0 {
        return Ok(Vec::new());
    }
    let nonce = transcript.public_grind(bits)?;
    writer.nonce(bits, nonce)?;
    Ok(transcript.challenge_vector(coordinates)?)
}

struct BatchRounds<'a, P> {
    prover: &'a mut P,
    rounds: usize,
    #[cfg(not(target_os = "zkvm"))]
    equality: Option<(&'a [F128], F128, UnivariatePoly<F128>)>,
}

impl<L: BatchedTreeLayer> ProveRounds<F128, BitzProveError> for BatchRounds<'_, BatchedLayer<'_, L>>
where
    BitzProveError: From<L::Error>,
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, BitzProveError> {
        let coefficients = self
            .prover
            .advance(bind, claim)?
            .ok_or(ProductTreeError::Bound)?;
        Ok(UnivariatePoly::new(coefficients))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), BitzProveError> {
        if self
            .prover
            .advance(Some(bind), F128::from_raw(0))?
            .is_some()
        {
            return Err(ProductTreeError::Bound.into());
        }
        Ok(())
    }
}

#[cfg(not(target_os = "zkvm"))]
impl<L: BatchedTreeLayer> ProveRounds<F128> for BatchRounds<'_, BatchedLayer<'_, L>>
where
    BitzProveError: From<L::Error>,
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let (point, prefix, previous) = self
            .equality
            .as_mut()
            .ok_or(SumcheckError::InvalidEqRoundState { round })?;
        let mut value = claim;
        if let Some(rho) = bind {
            let tau = round
                .checked_sub(1)
                .and_then(|index| point.get(index))
                .ok_or(SumcheckError::InvalidEqRoundState { round })?;
            *prefix *= F128::one() + *tau + rho;
            value = previous.evaluate(rho);
        }
        let tau = point
            .get(round)
            .ok_or(SumcheckError::InvalidEqRoundState { round })?;
        let coefficients = self
            .prover
            .advance(bind, value)
            .map_err(BitzProveError::from)
            .map_err(SumcheckError::backend)?
            .ok_or_else(|| SumcheckError::backend(ProductTreeError::Bound))?;
        #[cfg(all(test, feature = "test-utils"))]
        tests::observe(|trace| trace.bitz(bind, claim, value, &coefficients));
        let round = gruen_mul_linear(
            (*prefix * (F128::one() + *tau), *prefix * *tau),
            &coefficients,
        );
        *previous = UnivariatePoly::new(coefficients);
        Ok(round)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        #[cfg(all(test, feature = "test-utils"))]
        tests::observe(|trace| trace.finish(0, bind));
        ProveRounds::<F128, BitzProveError>::finish_rounds(self, bind)
            .map_err(SumcheckError::backend)
    }
}

#[cfg(not(target_os = "zkvm"))]
impl ProveRounds<F128> for BatchRounds<'_, CpuClaim<'_, '_, '_>> {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let (coefficients, equality) = self
            .prover
            .tick_round(bind, round)
            .map_err(binary_jolt_keccak::cpu_error)
            .map_err(SumcheckError::backend)?;
        #[cfg(all(test, feature = "test-utils"))]
        tests::observe(|trace| trace.keccak(bind, _claim, &coefficients, equality));
        if let Some(equality) = equality {
            Ok(gruen_mul_linear(equality, &coefficients[..3]))
        } else {
            Ok(UnivariatePoly::new(coefficients.to_vec()))
        }
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        #[cfg(all(test, feature = "test-utils"))]
        tests::observe(|trace| trace.finish(1, bind));
        self.prover
            .bind_tick_terminal(bind)
            .map_err(binary_jolt_keccak::cpu_error)
            .map_err(SumcheckError::backend)
    }
}
