//! Ordered host qualification driver for shared BitZ and Keccak ticks.
//! Enforces phase transitions, one-time final binds, non-circular combined
//! terminal checks before selector/beta, Keccak native -> Xbigint -> Keccak RAM
//! ordering, completion ledger multiplicity, and fail-closed first-error latching.

use binary_jolt_verifier::bitz::exponent::batch::{Batch, ARITY, ARITY_LOG};
use binary_jolt_verifier::bitz::exponent::claims::BitClaim;
use binary_jolt_verifier::bitz::exponent::gkr::{child_point, combine_children, product};
use binary_jolt_verifier::bitz::plan::Levels;
use binary_jolt_verifier::grinding::{GrindBits, VectorProver};
use binary_jolt_verifier::points::eq;
use binary_jolt_verifier::transcript::{absorb, Fields128, PreparedTranscript};
use jolt_field::F128;
use jolt_poly::{eval_round_wire, gruen_mul_linear, WireFormat};
use jolt_transcript::PrivateChannel;

use super::super::batch::{eval_raw_quartic, RAW_QUARTIC_FIELDS};
use super::super::ticks::{weight_equality, Command, Mix, Op, Step};
pub(crate) use super::abi::{AbsenceReceipt, BridgeExit, RegistrationReceipt};
use super::abi::{JointCaptureKey, JointError, JointInvocation, LeaseRange};
use super::drain::{drain_and_encode, EncodedDrain, ResidentDrain};
use super::plan::{GraphCache, JointPlan};

const ONE: F128 = F128::from_raw(1);

struct HeadDone {
    point: Vec<F128>,
    claim: F128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BindReceipt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CheckedSelector {
    pub coords: [F128; ARITY_LOG],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AbsorbedTriple {
    pub layer: u8,
    pub values: [F128; 3],
}

#[derive(Debug)]
pub(crate) struct PendingRam(pub u64);

pub(crate) trait GrindProvider<T: PreparedTranscript> {
    fn grind(&mut self, transcript: &mut T, bits: u32) -> Result<Option<u64>, JointError>;
}

#[derive(Default)]
pub(crate) struct SpongeGrindProvider;

impl<T: PreparedTranscript> GrindProvider<T> for SpongeGrindProvider {
    fn grind(&mut self, transcript: &mut T, bits: u32) -> Result<Option<u64>, JointError> {
        if bits == 0 {
            return Ok(None);
        }
        let _ = GrindBits::new(bits).ok_or(JointError::Difficulty)?;
        transcript
            .public_grind(bits)
            .map_err(|_| JointError::GrindExhausted)
    }
}

pub(crate) trait BitzLayerCursor {
    fn round(
        &mut self,
        prev: Option<F128>,
        round: usize,
        local_claim: F128,
    ) -> Result<[F128; RAW_QUARTIC_FIELDS], JointError>;
    fn last_bind(&mut self, rho: F128) -> Result<BindReceipt, JointError>;
    fn finish(self) -> Result<[F128; ARITY], JointError>;
}

pub(crate) trait BitzForestProducer<T: PreparedTranscript> {
    type Layer<'a>: BitzLayerCursor
    where
        Self: 'a;

    fn levels(&self) -> &Levels;
    fn bind_head(&mut self, transcript: &mut T) -> Result<(), JointError>;
    fn build_roots(&mut self, columns: &[F128]) -> Result<(Vec<F128>, F128), JointError>;
    fn begin_layer<'a>(
        &'a mut self,
        layer: u8,
        point: &'a [F128],
    ) -> Result<Self::Layer<'a>, JointError>;
    fn apply_selector(&mut self, selector: CheckedSelector) -> Result<(), JointError>;
    fn finish_leaves(&mut self, point: &[F128], claim: F128) -> Result<Vec<F128>, JointError>;
    fn normalize(
        &mut self,
        point: &[F128],
        leaves: &[F128],
        transcript: &mut T,
    ) -> Result<Vec<BitClaim>, JointError>;
}

pub(crate) type KeccakRoundOutput = ([F128; 4], Option<(F128, F128)>);

pub(crate) trait KeccakProducer<T: PreparedTranscript> {
    fn begin(&mut self, transcript: &mut T, vectors: &mut VectorProver) -> Result<u32, JointError>;
    fn lone_layer(&mut self, layer: u8, transcript: &mut T) -> Result<(), JointError>;
    fn tick_prologue(
        &mut self,
        layer: u8,
        transcript: &mut T,
    ) -> Result<(F128, [F128; 2]), JointError>;
    fn tick_round(
        &mut self,
        layer: u8,
        prev: Option<F128>,
        round: usize,
    ) -> Result<KeccakRoundOutput, JointError>;
    fn bind_tick_terminal(&mut self, layer: u8, rho: F128) -> Result<BindReceipt, JointError>;
    fn tick_terminals(
        &mut self,
        layer: u8,
        transcript: &mut T,
    ) -> Result<AbsorbedTriple, JointError>;
    fn evaluate_terminal(
        &self,
        layer: u8,
        triple: &AbsorbedTriple,
        bound: &[F128],
    ) -> Result<F128, JointError>;
    fn tick_beta(
        &mut self,
        layer: u8,
        sent: AbsorbedTriple,
        bound: &[F128],
        selector: CheckedSelector,
        transcript: &mut T,
    ) -> Result<(), JointError>;
    fn tail_through_split(
        &mut self,
        generation: u64,
        transcript: &mut T,
    ) -> Result<PendingRam, JointError>;
    fn register_ram(
        &mut self,
        pending: PendingRam,
        bridge: BridgeExit,
        transcript: &mut T,
    ) -> Result<(), JointError>;
}

pub(crate) trait BigintBridgeProducer<T: PreparedTranscript> {
    fn register(
        &mut self,
        generation: u64,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<RegistrationReceipt, JointError>;
}

#[derive(Default)]
pub(crate) struct AbsentBridge;

impl<T: PreparedTranscript> BigintBridgeProducer<T> for AbsentBridge {
    fn register(
        &mut self,
        _generation: u64,
        _transcript: &mut T,
        _vectors: &mut VectorProver,
    ) -> Result<RegistrationReceipt, JointError> {
        Err(JointError::Order)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct JointExecution {
    pub drain: EncodedDrain,
    pub reused_graph: bool,
    pub final_claims: Option<Vec<BitClaim>>,
}

pub(crate) struct JointDriver {
    cache: GraphCache,
    drain: Option<ResidentDrain>,
}

impl JointDriver {
    pub(crate) fn new() -> Self {
        Self {
            cache: GraphCache::default(),
            drain: None,
        }
    }

    pub(crate) fn cache(&self) -> &GraphCache {
        &self.cache
    }

    pub(crate) fn poison_scratch(&mut self) {
        if let Some(drain) = &mut self.drain {
            drain.poison();
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "binds qualification producers, plan, key, invocation, and transcript cursors"
    )]
    pub(crate) fn execute<T, B, K, R, G>(
        &mut self,
        plan: &JointPlan,
        key: JointCaptureKey,
        invocation: JointInvocation,
        leases: &[LeaseRange],
        bitz: Option<&mut B>,
        keccak: Option<&mut K>,
        bridge: &mut R,
        grind: &mut G,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<JointExecution, JointError>
    where
        T: PreparedTranscript,
        B: BitzForestProducer<T>,
        K: KeccakProducer<T> + ?Sized,
        R: BigintBridgeProducer<T> + ?Sized,
        G: GrindProvider<T> + ?Sized,
    {
        if plan.has_bitz() != bitz.is_some() || plan.has_keccak() != keccak.is_some() {
            return Err(JointError::Geometry);
        }
        let (reused_graph, transfers) = self.cache.prepare(key, plan, invocation, leases)?;
        let generation = invocation.proof_generation;
        let drain = self
            .drain
            .get_or_insert_with(|| ResidentDrain::new(plan, generation));
        drain.reset_for_generation(plan, generation);
        match run_commands(
            plan, generation, drain, bitz, keccak, bridge, grind, transcript, vectors,
        ) {
            Ok(final_claims) => Ok(JointExecution {
                drain: drain_and_encode(plan, drain, generation, reused_graph, transfers)?,
                reused_graph,
                final_claims,
            }),
            Err(error) => {
                drain.status.latch_error(&error);
                Err(error)
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single ordered state machine for the lowered command stream"
)]
fn run_commands<T, B, K, R, G>(
    plan: &JointPlan,
    generation: u64,
    drain: &mut ResidentDrain,
    mut bitz: Option<&mut B>,
    mut keccak: Option<&mut K>,
    bridge: &mut R,
    grind: &mut G,
    transcript: &mut T,
    vectors: &mut VectorProver,
) -> Result<Option<Vec<BitClaim>>, JointError>
where
    T: PreparedTranscript,
    B: BitzForestProducer<T>,
    K: KeccakProducer<T> + ?Sized,
    R: BigintBridgeProducer<T> + ?Sized,
    G: GrindProvider<T> + ?Sized,
{
    let commands = plan.commands();
    let device_cmds = plan.device_commands();
    let rec = |drain: &mut ResidentDrain, i: usize| {
        let d = &device_cmds[i];
        drain.record_receipt(
            i,
            d.op,
            d.expected_receipt_layer(),
            d.expected_receipt_round(),
        )
    };
    let mut head: Option<HeadDone> = None;
    let mut columns = Vec::new();
    let mut roots_saved = None;
    let mut leaves_saved = None;
    let mut claims_saved = None;
    let mut pending_ram: Option<PendingRam> = None;
    let mut bridge_exit: Option<BridgeExit> = None;
    let mut idx = 0usize;

    while idx < commands.len() {
        let cmd = &commands[idx];
        match cmd.op {
            Op::BitzHead => {
                if head.is_some() {
                    return Err(JointError::Order);
                }
                bitz.as_mut()
                    .ok_or(JointError::Geometry)?
                    .bind_head(transcript)?;
                rec(drain, idx)?;
                idx += 1;
            }
            Op::Columns { bits } => {
                columns = draw_cmd(drain, cmd, cmd.challenges.len(), bits, grind, transcript)?;
                rec(drain, idx)?;
                idx += 1;
            }
            Op::Roots => {
                let producer = bitz.as_mut().ok_or(JointError::Geometry)?;
                let (roots, terminal) = producer.build_roots(&columns)?;
                let batch = Batch::new(producer.levels());
                drain.write_fields(cmd.writer, cmd.fields.start, &roots)?;
                batch
                    .bind_roots(transcript, &roots)
                    .map_err(|_| JointError::Claim)?;
                if batch.slot_log() == 0 {
                    let claim = batch
                        .root_claim(&[], &roots, terminal)
                        .map_err(|_| JointError::Claim)?;
                    head = Some(HeadDone {
                        point: columns.clone(),
                        claim,
                    });
                } else {
                    roots_saved = Some((roots, terminal));
                }
                rec(drain, idx)?;
                idx += 1;
            }
            Op::Slots { bits } => {
                let slots = draw_cmd(drain, cmd, cmd.challenges.len(), bits, grind, transcript)?;
                let batch = Batch::new(bitz.as_ref().ok_or(JointError::Geometry)?.levels());
                let (roots, terminal) = roots_saved.take().ok_or(JointError::Order)?;
                let claim = batch
                    .root_claim(&slots, &roots, terminal)
                    .map_err(|_| JointError::Claim)?;
                let mut point = columns.clone();
                point.extend(slots);
                head = Some(HeadDone { point, claim });
                rec(drain, idx)?;
                idx += 1;
            }
            Op::KeccakHead => {
                if plan.has_bitz() && head.is_none() {
                    return Err(JointError::Order);
                }
                let draws = keccak
                    .as_mut()
                    .ok_or(JointError::Geometry)?
                    .begin(transcript, vectors)?;
                if cmd.vectors.start != drain.vector_cursor
                    || cmd.vectors.end != drain.vector_cursor + draws
                {
                    return Err(JointError::Order);
                }
                drain.vector_cursor = cmd.vectors.end;
                rec(drain, idx)?;
                idx += 1;
            }
            Op::KeccakLayer { .. } => {
                let k_layer = cmd.keccak.ok_or(JointError::Geometry)?;
                keccak
                    .as_mut()
                    .ok_or(JointError::Geometry)?
                    .lone_layer(k_layer, transcript)?;
                rec(drain, idx)?;
                idx += 1;
            }
            Op::BeginLayer(_) => {
                let b_layer_idx = cmd.bitz.ok_or(JointError::Geometry)?;
                let k_layer_opt = cmd.keccak;
                let shared = k_layer_opt.is_some();
                let head_state = head.as_mut().ok_or(JointError::Order)?;
                rec(drain, idx)?;
                idx += 1;

                let bitz_producer = bitz.as_mut().ok_or(JointError::Geometry)?;
                let column_log = Batch::new(bitz_producer.levels()).column_log();
                let old_point = head_state.point.clone();
                let old_claim = head_state.claim;
                let mut b_cursor = bitz_producer.begin_layer(b_layer_idx, &old_point)?;

                if commands.get(idx).is_some_and(|c| c.op == Op::BindInput) {
                    binary_jolt_verifier::transcript::bind_derived_clear_hook(
                        transcript, &old_claim,
                    );
                    rec(drain, idx)?;
                    idx += 1;
                }
                let mut mix_opt = if shared {
                    if commands.get(idx).map(|c| c.op) != Some(Op::Prologue) {
                        return Err(JointError::Order);
                    }
                    let k_layer = k_layer_opt.ok_or(JointError::Order)?;
                    let (k_product, alphas) = keccak
                        .as_mut()
                        .ok_or(JointError::Geometry)?
                        .tick_prologue(k_layer, transcript)?;
                    rec(drain, idx)?;
                    idx += 1;
                    Some(Mix::new([old_claim, k_product], alphas))
                } else {
                    None
                };

                let (mut standalone_claim, mut bitz_prefix, mut bitz_local_claim) =
                    (old_claim, ONE, old_claim);
                let (mut bitz_prev_raw, mut bitz_prev_rho, mut keccak_prev_rho) = (
                    None::<[F128; RAW_QUARTIC_FIELDS]>,
                    None::<F128>,
                    None::<F128>,
                );
                let (mut bitz_final, mut keccak_final) = (None, None);
                let (mut bound, mut k_rounds_bound) = (Vec::new(), 0usize);

                while let Some(Op::Round(r)) = commands.get(idx).map(|c| c.op) {
                    let round_cmd = &commands[idx];
                    let r_idx = r.index as usize;
                    if let Some(mix) = mix_opt.as_mut() {
                        let k_layer = k_layer_opt.ok_or(JointError::Order)?;
                        let b_poly = if r.bitz == Step::Pad {
                            Vec::new()
                        } else {
                            if bitz_final.is_some() {
                                return Err(JointError::Order);
                            }
                            if let Some(prev_rho) = bitz_prev_rho {
                                let prev_tau = *old_point
                                    .get(r_idx.checked_sub(1).ok_or(JointError::Order)?)
                                    .ok_or(JointError::Geometry)?;
                                bitz_prefix *= ONE + prev_tau + prev_rho;
                                bitz_local_claim = eval_raw_quartic(
                                    &bitz_prev_raw.ok_or(JointError::Order)?,
                                    prev_rho,
                                );
                            }
                            let tau = *old_point.get(r_idx).ok_or(JointError::Geometry)?;
                            let raw = b_cursor.round(bitz_prev_rho, r_idx, bitz_local_claim)?;
                            bitz_prev_raw = Some(raw);
                            let mut weighted = raw.to_vec();
                            weight_equality(&mut weighted, bitz_prefix, tau);
                            weighted
                        };
                        let k_poly = if r.keccak == Step::Pad {
                            Vec::new()
                        } else {
                            if keccak_final.is_some() {
                                return Err(JointError::Order);
                            }
                            let (coeffs, eq_opt) = keccak
                                .as_mut()
                                .ok_or(JointError::Geometry)?
                                .tick_round(k_layer, keccak_prev_rho, r_idx)?;
                            if let Some((lo, hi)) = eq_opt {
                                gruen_mul_linear((lo, hi), &coeffs[..3])
                                    .coefficients()
                                    .to_vec()
                            } else {
                                coeffs.to_vec()
                            }
                        };
                        let pending = mix.prepare(r, [&b_poly[..], &k_poly[..]])?;
                        let wire = pending.wire().to_vec();
                        drain.write_fields(round_cmd.writer, round_cmd.fields.start, &wire)?;
                        transcript.append_private(&wire);
                        let rho = draw_cmd(drain, round_cmd, 1, r.bits, grind, transcript)?[0];
                        pending.bind(rho)?;
                        bound.push(rho);
                        if r.bitz != Step::Pad {
                            bitz_prev_rho = Some(rho);
                            if r.bitz == Step::Last {
                                let tau = *old_point.get(r_idx).ok_or(JointError::Geometry)?;
                                bitz_prefix *= ONE + tau + rho;
                                bitz_final = Some(b_cursor.last_bind(rho)?);
                            }
                        }
                        if r.keccak != Step::Pad {
                            k_rounds_bound += 1;
                            keccak_prev_rho = Some(rho);
                            if r.keccak == Step::Last {
                                keccak_final = Some(
                                    keccak
                                        .as_mut()
                                        .ok_or(JointError::Geometry)?
                                        .bind_tick_terminal(k_layer, rho)?,
                                );
                            }
                        }
                    } else {
                        let tau = *old_point.get(r_idx).ok_or(JointError::Geometry)?;
                        let raw = b_cursor.round(bitz_prev_rho, r_idx, standalone_claim)?;
                        let wire = &raw[1..];
                        drain.write_fields(round_cmd.writer, round_cmd.fields.start, wire)?;
                        transcript.append_private(wire);
                        let rho = draw_cmd(drain, round_cmd, 1, r.bits, grind, transcript)?[0];
                        standalone_claim = eval_round_wire(
                            WireFormat::EqFactored { tau },
                            wire,
                            standalone_claim,
                            rho,
                        );
                        bound.push(rho);
                        bitz_prev_rho = Some(rho);
                        if r.bitz == Step::Last {
                            bitz_final = Some(b_cursor.last_bind(rho)?);
                        }
                    }
                    rec(drain, idx)?;
                    idx += 1;
                }

                if commands.get(idx).map(|c| c.op) != Some(Op::Children)
                    || (!old_point.is_empty() && bitz_final.is_none())
                {
                    return Err(JointError::Order);
                }
                let children = b_cursor.finish()?;
                drain.write_fields(commands[idx].writer, commands[idx].fields.start, &children)?;
                absorb(
                    transcript,
                    &Fields128::new(&children, ARITY).map_err(|_| JointError::Geometry)?,
                );
                rec(drain, idx)?;
                idx += 1;

                let absorbed_triple = if shared {
                    if commands.get(idx).map(|c| c.op) != Some(Op::Terminals)
                        || keccak_final.is_none()
                    {
                        return Err(JointError::Order);
                    }
                    let k_layer = k_layer_opt.ok_or(JointError::Order)?;
                    let triple = keccak
                        .as_mut()
                        .ok_or(JointError::Geometry)?
                        .tick_terminals(k_layer, transcript)?;
                    rec(drain, idx)?;
                    idx += 1;
                    Some(triple)
                } else {
                    None
                };

                if commands.get(idx).map(|c| c.op) != Some(Op::Check) {
                    return Err(JointError::Order);
                }
                let b_bound = &bound[..old_point.len()];
                if let Some(mix) = mix_opt.as_ref() {
                    let k_layer = k_layer_opt.ok_or(JointError::Order)?;
                    let triple = absorbed_triple.ok_or(JointError::Order)?;
                    let k_opened = keccak
                        .as_ref()
                        .ok_or(JointError::Geometry)?
                        .evaluate_terminal(k_layer, &triple, &bound[..k_rounds_bound])?;
                    let b_eq = eq(&old_point, b_bound).map_err(|_| JointError::Geometry)?;
                    if (!old_point.is_empty() && b_eq != bitz_prefix)
                        || !mix.terminal([b_eq * product(&children), k_opened])
                    {
                        return Err(JointError::Claim);
                    }
                } else if standalone_claim != product(&children) {
                    return Err(JointError::Claim);
                }
                rec(drain, idx)?;
                idx += 1;

                let Some(Op::Selector { bits }) = commands.get(idx).map(|c| c.op) else {
                    return Err(JointError::Order);
                };
                let sel_vec = draw_cmd(drain, &commands[idx], ARITY_LOG, bits, grind, transcript)?;
                let selector = CheckedSelector {
                    coords: sel_vec.try_into().map_err(|_| JointError::Geometry)?,
                };
                bitz_producer.apply_selector(selector)?;
                head_state.claim = combine_children(&children, &selector.coords);
                head_state.point = child_point(b_bound, column_log, &selector.coords);
                rec(drain, idx)?;
                idx += 1;

                if shared {
                    if commands.get(idx).map(|c| c.op) != Some(Op::Beta) {
                        return Err(JointError::Order);
                    }
                    let k_layer = k_layer_opt.ok_or(JointError::Order)?;
                    keccak.as_mut().ok_or(JointError::Geometry)?.tick_beta(
                        k_layer,
                        absorbed_triple.ok_or(JointError::Order)?,
                        &bound[..k_rounds_bound],
                        selector,
                        transcript,
                    )?;
                    rec(drain, idx)?;
                    idx += 1;
                }
            }
            Op::Leaves => {
                let head_state = head.as_ref().ok_or(JointError::Order)?;
                let producer = bitz.as_mut().ok_or(JointError::Geometry)?;
                let leaves = producer.finish_leaves(&head_state.point, head_state.claim)?;
                drain.write_fields(cmd.writer, cmd.fields.start, &leaves)?;
                Batch::new(producer.levels())
                    .bind_leaves(transcript, &leaves)
                    .map_err(|_| JointError::Claim)?;
                leaves_saved = Some(leaves);
                rec(drain, idx)?;
                idx += 1;
            }
            Op::Normalize => {
                let head_state = head.as_ref().ok_or(JointError::Order)?;
                let leaves = leaves_saved.as_ref().ok_or(JointError::Order)?;
                let claims = bitz.as_mut().ok_or(JointError::Geometry)?.normalize(
                    &head_state.point,
                    leaves,
                    transcript,
                )?;
                claims_saved = Some(claims);
                rec(drain, idx)?;
                idx += 1;
            }
            Op::KeccakTail => {
                if pending_ram.is_some() {
                    return Err(JointError::Order);
                }
                pending_ram = Some(
                    keccak
                        .as_mut()
                        .ok_or(JointError::Geometry)?
                        .tail_through_split(generation, transcript)?,
                );
                rec(drain, idx)?;
                idx += 1;
            }
            Op::Split => {
                if pending_ram.is_none() {
                    return Err(JointError::Order);
                }
                rec(drain, idx)?;
                idx += 1;
            }
            Op::BigintRegistration => {
                if bridge_exit.is_some() || (plan.has_shared() && pending_ram.is_none()) {
                    return Err(JointError::Order);
                }
                let receipt = bridge.register(generation, transcript, vectors)?;
                if receipt.generation() != generation {
                    return Err(JointError::Generation);
                }
                if cmd.vectors.start != drain.vector_cursor
                    || cmd.vectors.end != drain.vector_cursor + 1
                {
                    return Err(JointError::Order);
                }
                drain.vector_cursor = cmd.vectors.end;
                bridge_exit = Some(BridgeExit::Registered(receipt));
                rec(drain, idx)?;
                idx += 1;
            }
            Op::RegisterRam => {
                let pending = pending_ram.take().ok_or(JointError::Order)?;
                if pending.0 != generation {
                    return Err(JointError::Generation);
                }
                let exit = match bridge_exit.take() {
                    Some(exit) => exit,
                    None if !plan.front().registration => {
                        BridgeExit::Absent(AbsenceReceipt::new(generation))
                    }
                    None => return Err(JointError::Order),
                };
                if exit.generation() != generation {
                    return Err(JointError::Generation);
                }
                keccak
                    .as_mut()
                    .ok_or(JointError::Geometry)?
                    .register_ram(pending, exit, transcript)?;
                rec(drain, idx)?;
                idx += 1;
            }
            Op::Outer => {
                if pending_ram.is_some() {
                    return Err(JointError::Order);
                }
                rec(drain, idx)?;
                idx += 1;
            }
            Op::BindInput
            | Op::Prologue
            | Op::Round(_)
            | Op::Children
            | Op::Terminals
            | Op::Check
            | Op::Selector { .. }
            | Op::Beta => return Err(JointError::Order),
        }
    }
    Ok(claims_saved)
}

fn draw_cmd<T: PreparedTranscript, G: GrindProvider<T> + ?Sized>(
    drain: &mut ResidentDrain,
    cmd: &Command,
    count: usize,
    bits: u32,
    grind: &mut G,
    transcript: &mut T,
) -> Result<Vec<F128>, JointError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let nonce = grind.grind(transcript, bits)?;
    drain.write_nonce(cmd.writer, cmd.nonces.start, bits, nonce)?;
    let drawn = transcript
        .challenge_vector(count)
        .map_err(|e| JointError::Producer(e.to_string()))?;
    let end = cmd
        .challenges
        .start
        .checked_add(u32::try_from(count).map_err(|_| JointError::Overflow)?)
        .ok_or(JointError::Overflow)?;
    if cmd.challenges.start != drain.challenge_cursor {
        drain.status.latch_error(&JointError::Order);
        return Err(JointError::Order);
    }
    drain.challenge_cursor = end;
    Ok(drawn)
}
