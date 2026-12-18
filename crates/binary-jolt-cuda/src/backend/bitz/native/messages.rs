//! Decode the device's ordered sends at the two commitment cuts. The verifier
//! owns both transcript replays, including all nonce and residue checks.

use binary_jolt_integer::Modulus;
use binary_jolt_kernels::round::eq::eq_table;
pub(super) use binary_jolt_prover::bitz::exponent::Messages as ForestWriter;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::{
    bitz::{
        exponent::{
            self,
            batch::{Batch, BatchLayer, GrindSite, ARITY, ARITY_LOG},
            bind_terminal_partials,
            gkr::{child_point, combine_children},
            proof::ProofWriter,
            terminal_root, PublicInput,
        },
        generator::RowBases,
        leaves::{self, BoundLeaves},
        piop::{self, IntegerLayout, LogicalBitQuery, PiopProof, SumcheckWire},
        plan::{BitzPlan, BitzVersion},
        prime,
        proof::ArithmeticProof,
    },
    grinding::GrindBits,
    transcript::{absorb, bind_derived_clear_hook, BinaryJoltTranscript, Fields128},
};
use jolt_field::F128;
use jolt_transcript::{FieldTranscript, PrivateChannel, Transcript};

use crate::backend::bitz::{device_error, BitzError};

struct Messages<'a>(&'a [F128]);

impl<'a> Messages<'a> {
    fn values(&mut self, count: usize) -> Result<&'a [F128], BitzError> {
        self.0.split_off(..count).ok_or(BitzError::ScheduleReceipt)
    }

    fn word(&mut self) -> Result<u128, BitzError> {
        let value = self.0.split_off_first().ok_or(BitzError::ScheduleReceipt)?;
        Ok(value.to_raw())
    }

    fn nonce(&mut self) -> Result<u64, BitzError> {
        self.word()?
            .try_into()
            .map_err(|_| BitzError::ScheduleReceipt)
    }

    fn sumcheck(&mut self, count: usize, bits: u8) -> Result<SumcheckWire, BitzError> {
        let mut wire = SumcheckWire::default();
        for _ in 0..count {
            wire.rounds.push([self.word()?, self.word()?]);
            if bits != 0 {
                wire.pow_nonces.push(self.nonce()?);
            }
        }
        Ok(wire)
    }
}

pub(super) struct Front {
    pub(super) nonce: Option<u32>,
    pub(super) piop: PiopProof,
    pub(super) modulus: Modulus,
    point: Vec<u128>,
}

pub(super) fn front(
    transcript: &mut BinaryJoltTranscript,
    integer: &IntegerLayout,
    plan: &BitzPlan,
    version: &BitzVersion,
    messages: &[F128],
) -> Result<Front, BitzError> {
    let mut wire = Messages(messages);
    let submitted = u32::try_from(wire.word()?).map_err(|_| BitzError::ScheduleReceipt)?;
    let nonce = prime::projection_bits(plan.schedule.prime)
        .map_err(device_error)?
        .map(|_| submitted);
    let modulus =
        prime::verify_planned(transcript, &plan.schedule, version, nonce).map_err(device_error)?;
    if (nonce.is_none() && submitted != 0) || wire.word()? != modulus.value() {
        return Err(BitzError::ScheduleReceipt);
    }
    let grind = plan
        .schedule
        .prime
        .fq_grind(plan.schedule.sites, modulus.value())
        .map_err(device_error)?;
    let piop = PiopProof {
        outer_nonce: (grind.joint != 0).then(|| wire.nonce()).transpose()?,
        outer: wire.sumcheck(integer.log_slots(), grind.outer)?,
        claims: wire
            .values(3 * integer.equation_slots())?
            .iter()
            .map(|v| v.to_raw())
            .collect(),
        inner_nonce: (grind.lambda != 0).then(|| wire.nonce()).transpose()?,
        inner: wire.sumcheck(integer.log_bits(), grind.inner)?,
        value: wire.word()?,
    };
    if !wire.0.is_empty() {
        return Err(BitzError::ScheduleReceipt);
    }
    let point = modulus
        .with_lease(|fq| {
            piop::verify(&fq, integer, &piop, transcript).map(|query| {
                query
                    .point
                    .into_iter()
                    .map(|r| fq.to_canonical(r))
                    .collect()
            })
        })
        .map_err(device_error)?
        .map_err(device_error)?;
    Ok(Front {
        nonce,
        piop,
        modulus,
        point,
    })
}

pub(super) fn sites(plan: &BitzPlan) -> Result<Vec<F128>, BitzError> {
    let mut sites = Vec::new();
    for (_, bits, count) in
        Batch::new(&plan.schedule.levels).grind_sites::<BinaryJoltTranscript>()?
    {
        let bound = if bits == 0 {
            0
        } else {
            GrindBits::new(bits).ok_or(BitzError::Shape)?.nonce_bound()
        };
        let descriptor = F128::from_raw(u128::from(bits) | (u128::from(bound) << 64));
        sites.extend(std::iter::repeat_n(descriptor, count));
    }
    Ok(sites)
}

pub(super) fn forest(
    transcript: &mut BinaryJoltTranscript,
    integer: &IntegerLayout,
    plan: &BitzPlan,
    messages: &[F128],
    partials: Vec<u128>,
    front: Front,
) -> Result<(ArithmeticProof, BoundLeaves), BitzError> {
    let levels = &plan.schedule.levels;
    let batch = Batch::new(levels);
    let mut wire = Messages(messages);
    let mut writer = ProofWriter::default();
    for (site, bits, count) in batch.grind_sites::<BinaryJoltTranscript>()? {
        let fields = match site {
            GrindSite::Root => 0,
            GrindSite::Slot => batch.asserted_root_count(),
            GrindSite::Round { .. } | GrindSite::Child { .. } => ARITY,
        };
        for _ in 0..count {
            writer.values(wire.values(fields)?);
            writer.nonce(bits, (bits != 0).then(|| wire.nonce()).transpose()?)?;
        }
    }
    writer.values(wire.values(batch.forest_count())?);
    let exponent = writer.finish();
    let claims = front
        .modulus
        .with_lease(|fq| {
            let query = LogicalBitQuery {
                point: front
                    .point
                    .into_iter()
                    .map(|r| fq.from_canonical(r))
                    .collect::<Result<_, _>>()
                    .map_err(device_error)?,
                value: fq.from_canonical(front.piop.value).map_err(device_error)?,
            };
            let tensor = leaves::query_tensor(&fq, integer, &query).map_err(device_error)?;
            let input = PublicInput {
                prime: fq,
                tensor: &tensor.tensor,
                target: tensor.target,
                levels,
            };
            exponent::verify(&input, &partials, &exponent, transcript).map_err(BitzError::from)
        })
        .map_err(device_error)??;
    let bound = leaves::combine(integer, levels, &claims, transcript)
        .and_then(|compiled| compiled.bind(wire.0, transcript))
        .map_err(device_error)?;
    let proof = ArithmeticProof {
        prime_nonce: front.nonce,
        piop: front.piop,
        auxiliary: None,
        partials,
        exponent,
        splits: wire.0.to_vec(),
        prologue_nonce: None,
        sparse_endpoints: Vec::new(),
    };
    Ok((proof, bound))
}

/// Replays the `Op::Roots` output prefix into `transcript` and `ProofWriter`,
/// returning the initial layer-0 `(point, claim)` verified against `terminal_root`.
pub(super) fn forest_head(
    transcript: &mut BinaryJoltTranscript,
    plan: &BitzPlan,
    messages: &[F128],
    partials: &[u128],
    output: &mut Output,
) -> Result<(ProofWriter, Vec<F128>, F128), BitzError> {
    let batch = Batch::new(&plan.schedule.levels);
    let mut wire = Messages(messages);
    let mut component = ProofWriter::default();
    let mut writer = ForestWriter::new(&mut component, Some(output));

    bind_terminal_partials(transcript, partials).map_err(device_error)?;
    let root_bits = batch.root_grind_bits::<BinaryJoltTranscript>()?;
    let root_nonce = (root_bits != 0).then(|| wire.nonce()).transpose()?;
    writer.nonce(root_bits, root_nonce)?;
    transcript
        .check_public_grind(root_bits, root_nonce)
        .map_err(|_| BitzError::ScheduleReceipt)?;
    let columns = transcript
        .challenge_vector(batch.column_log())
        .map_err(|_| BitzError::ScheduleReceipt)?;

    let roots = wire.values(batch.asserted_root_count())?;
    writer.fields("bitz.roots", roots);
    batch.bind_roots(transcript, roots)?;
    let slot_bits = batch.slot_grind_bits::<BinaryJoltTranscript>()?;
    let slot_nonce = (slot_bits != 0).then(|| wire.nonce()).transpose()?;
    writer.nonce(slot_bits, slot_nonce)?;
    transcript
        .check_public_grind(slot_bits, slot_nonce)
        .map_err(|_| BitzError::ScheduleReceipt)?;
    let slot_point = transcript
        .challenge_vector(batch.slot_log())
        .map_err(|_| BitzError::ScheduleReceipt)?;
    if !wire.0.is_empty() {
        return Err(BitzError::ScheduleReceipt);
    }

    let terminal = plan
        .schedule
        .levels
        .as_slice()
        .last()
        .ok_or(BitzError::Shape)?;
    let col_log = usize::from(terminal.left().column_log());
    let col_weights = eq_table(columns.get(..col_log).ok_or(BitzError::Shape)?, None);
    let t_root = terminal_root(&col_weights, partials);
    let claim = batch.root_claim(&slot_point, roots, t_root)?;
    let mut point = columns;
    point.extend(slot_point);
    Ok((component, point, claim))
}

/// Replays one standalone (unshared) BitZ layer emitted by `ForestWriter` into
/// `transcript` and `writer`, returning the next `(point, claim)`.
pub(super) fn forest_unshared_layer(
    transcript: &mut BinaryJoltTranscript,
    batch: Batch<'_>,
    layer: BatchLayer,
    claim: F128,
    messages: &[F128],
    mut writer: ForestWriter<'_>,
) -> Result<(Vec<F128>, F128), BitzError> {
    let mut wire = Messages(messages);
    let parent_vars = layer.parent_vars();
    if parent_vars > 0 {
        bind_derived_clear_hook(transcript, &claim);
    }
    let mut bound = Vec::with_capacity(parent_vars);
    for round in 0..parent_vars {
        let coeffs = wire.values(ARITY)?;
        writer.fields("bitz.round", coeffs);
        transcript.append_private(coeffs);
        let bits = layer.round_grind_bits::<BinaryJoltTranscript>(round)?;
        let nonce = (bits != 0).then(|| wire.nonce()).transpose()?;
        writer.nonce(bits, nonce)?;
        transcript
            .check_public_grind(bits, nonce)
            .map_err(|_| BitzError::ScheduleReceipt)?;
        bound.push(
            transcript
                .challenge()
                .map_err(|_| BitzError::ScheduleReceipt)?,
        );
    }
    let children = wire.values(ARITY)?;
    writer.fields("bitz.children", children);
    absorb(
        transcript,
        &Fields128::new(children, ARITY).map_err(device_error)?,
    );
    let child_bits = layer.child_grind_bits::<BinaryJoltTranscript>()?;
    let child_nonce = (child_bits != 0).then(|| wire.nonce()).transpose()?;
    writer.nonce(child_bits, child_nonce)?;
    transcript
        .check_public_grind(child_bits, child_nonce)
        .map_err(|_| BitzError::ScheduleReceipt)?;
    let selector = transcript
        .challenge_vector(ARITY_LOG)
        .map_err(|_| BitzError::ScheduleReceipt)?;
    if !wire.0.is_empty() {
        return Err(BitzError::ScheduleReceipt);
    }
    let next_claim = combine_children(children, &selector);
    let next_point = child_point(&bound, batch.column_log(), &selector);
    Ok((next_point, next_claim))
}

/// Closes a shared-tick BitZ forest from the `Op::Compile` / `Op::Normalize`
/// output suffix (`leaves` + `splits`), verifying the bottom-layer leaf identity,
/// binding leaves and splits into `transcript`, and building `ArithmeticProof` + `BoundLeaves`.
#[expect(
    clippy::too_many_arguments,
    reason = "closes shared-tick forest with verified endpoint, output suffix, partials, and front"
)]
pub(super) fn forest_tail(
    transcript: &mut BinaryJoltTranscript,
    integer: &IntegerLayout,
    plan: &BitzPlan,
    point: &[F128],
    claim: F128,
    messages: &[F128],
    partials: Vec<u128>,
    front: Front,
    mut writer: ProofWriter,
    output: Option<&mut Output>,
) -> Result<(ArithmeticProof, BoundLeaves), BitzError> {
    let levels = &plan.schedule.levels;
    let batch = Batch::new(levels);
    let mut wire = Messages(messages);
    let leaves = wire.values(batch.forest_count())?;
    if let Some(output) = output {
        output.fields("bitz.leaves", leaves);
        output.fields("bitz.splits", wire.0);
    } else {
        writer.values(leaves);
    }
    batch.check_leaf_claim(point, leaves, claim)?;
    batch.bind_leaves(transcript, leaves)?;
    let exponent = writer.finish();
    let claims = front
        .modulus
        .with_lease(|fq| {
            let query = LogicalBitQuery {
                point: front
                    .point
                    .into_iter()
                    .map(|r| fq.from_canonical(r))
                    .collect::<Result<_, _>>()
                    .map_err(device_error)?,
                value: fq.from_canonical(front.piop.value).map_err(device_error)?,
            };
            let tensor = leaves::query_tensor(&fq, integer, &query).map_err(device_error)?;
            let input = PublicInput {
                prime: fq,
                tensor: &tensor.tensor,
                target: tensor.target,
                levels,
            };
            let level_tensors = input.level_tensors()?;
            let row_bases = input
                .levels
                .as_slice()
                .iter()
                .zip(&level_tensors)
                .zip(input.row_sources())
                .map(|((level, t), source)| {
                    RowBases::new(&input.prime, t, usize::from(level.r()), source)
                })
                .collect::<Vec<_>>();
            batch
                .bit_claims(point, leaves, &partials, &row_bases)
                .map_err(BitzError::from)
        })
        .map_err(device_error)??;
    let bound = leaves::combine(integer, levels, &claims, transcript)
        .and_then(|compiled| compiled.bind(wire.0, transcript))
        .map_err(device_error)?;
    let proof = ArithmeticProof {
        prime_nonce: front.nonce,
        piop: front.piop,
        auxiliary: None,
        partials,
        exponent,
        splits: wire.0.to_vec(),
        prologue_nonce: None,
        sparse_endpoints: Vec::new(),
    };
    Ok((proof, bound))
}
