//! Host Keccak GKR qualification adapter (`#[cfg(test)]`) connecting
//! `binary_jolt_keccak::ProvingClaim` and `binary_jolt_keccak_gkr::VerificationClaim`
//! into [`KeccakProducer`] on explicit resident inputs.

use std::collections::VecDeque;
use std::marker::PhantomData;

use binary_jolt_keccak::{
    gkr_schedule_with_ticks, prove_ticked_tail, Claims, OutputClaim, PermutationStatement, Proof,
    ProveError, ProverBackend, ProvingClaim, Shape, Witness,
};
use binary_jolt_keccak_gkr::{verify_head as gkr_verify_head, Challenger};
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::points::eq;
use binary_jolt_verifier::transcript::RecordedTranscript;
use jolt_field::F128;
use jolt_transcript::TranscriptEvent;

use crate::keccak_gkr::KeccakGkrBackend;

use super::abi::JointError;
use super::driver::{
    AbsorbedTriple, BindReceipt, BridgeExit, CheckedSelector, KeccakProducer, KeccakRoundOutput,
    PendingRam,
};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct KeccakFaults {
    pub tamper_product_layer: Option<u8>,
    pub tamper_terminal_layer: Option<u8>,
}

struct ShadowChallenger {
    samples: VecDeque<F128>,
    underflow: bool,
}

impl Challenger for ShadowChallenger {
    fn observe_label(&mut self, _label: &[u8]) {}
    fn observe(&mut self, _value: F128) {}
    fn sample(&mut self) -> F128 {
        self.samples.pop_front().unwrap_or_else(|| {
            self.underflow = true;
            F128::default()
        })
    }
    fn redraw(&mut self) -> F128 {
        self.sample()
    }
}

#[derive(Clone)]
enum RecordedLayer {
    Lone {
        messages: Vec<F128>,
        samples: Vec<F128>,
    },
    Shared {
        prologue: (Vec<F128>, Vec<F128>),
        terminals: [F128; 3],
        bound: Vec<F128>,
        beta: F128,
    },
}

fn extract_events(
    events: &[TranscriptEvent<F128>],
    after_challenge: bool,
) -> (Vec<F128>, Vec<F128>) {
    let mut seen_challenge = !after_challenge;
    let (mut fields, mut challenges) = (Vec::new(), Vec::new());
    for event in events {
        match event {
            TranscriptEvent::Challenges(vals) => {
                seen_challenge = true;
                challenges.extend_from_slice(vals);
            }
            TranscriptEvent::Absorb(bytes) if seen_challenge && bytes.len() == 16 => {
                let raw: [u8; 16] = bytes.as_slice().try_into().unwrap_or([0; 16]);
                fields.push(F128::from_raw(u128::from_le_bytes(raw)));
            }
            _ => {}
        }
    }
    (fields, challenges)
}

pub(crate) struct RealKeccakProducer<'a, B: ProverBackend, H, F> {
    shape: Shape,
    output: &'a OutputClaim,
    head: Option<H>,
    tail: Option<F>,
    claim: Option<ProvingClaim<'a, B>>,
    vector_draws: u32,
    head_trace: (Vec<F128>, Vec<F128>),
    completed: Vec<RecordedLayer>,
    active: Option<(u8, Vec<F128>, Vec<F128>)>,
    bound_final: bool,
    ram_registered: bool,
    finished: Option<(Proof, Claims)>,
    faults: KeccakFaults,
    _transcript: PhantomData<fn(&mut RecordedTranscript)>,
}

pub(crate) type RealKeccakOutcome<R> = (R, Option<(Proof, Claims)>, bool);

#[expect(
    clippy::too_many_arguments,
    reason = "passes explicit statement, output claim, witness, tick mask, corners, and faults"
)]
pub(crate) fn with_real_keccak<R>(
    statement: &PermutationStatement,
    output: &OutputClaim,
    witness: &Witness,
    ticked: u32,
    corners: [Option<usize>; 2],
    vector_draws: u32,
    faults: KeccakFaults,
    body: impl FnOnce(&mut dyn KeccakProducer<RecordedTranscript>) -> Result<R, JointError>,
) -> Result<RealKeccakOutcome<R>, JointError> {
    let shape = witness.shape();
    if shape.depth() == 12 {
        let _ = KeccakGkrBackend::resident_plan(shape, corners[0], corners[1], ticked)
            .map_err(|e| JointError::Producer(e.to_string()))?;
    }
    let schedule =
        gkr_schedule_with_ticks(shape, ticked).map_err(|e| JointError::Producer(e.to_string()))?;
    let mut backend = witness
        .cpu_backend()
        .map_err(|e| JointError::Producer(e.to_string()))?;
    if backend.shape() != shape {
        return Err(JointError::Geometry);
    }
    let schedule_ref = &schedule;
    let mut backend_opt = Some(&mut backend);
    let head = move |transcript: &mut RecordedTranscript| {
        let backend = backend_opt.take().ok_or(JointError::Order)?;
        statement
            .prove_ticked_head(transcript, schedule_ref, backend)
            .map_err(|e| JointError::Producer(e.to_string()))
    };
    let tail = |transcript: &mut RecordedTranscript, claim: ProvingClaim<'_, _>| {
        let sched = gkr_schedule_with_ticks(shape, ticked)
            .map_err(|e| JointError::Producer(e.to_string()))?;
        prove_ticked_tail(transcript, &sched, claim)
            .map_err(|e| JointError::Producer(e.to_string()))
    };
    let mut producer = RealKeccakProducer {
        shape,
        output,
        head: Some(head),
        tail: Some(tail),
        claim: None,
        vector_draws,
        head_trace: (Vec::new(), Vec::new()),
        completed: Vec::new(),
        active: None,
        bound_final: false,
        ram_registered: false,
        finished: None,
        faults,
        _transcript: PhantomData,
    };
    let out = body(&mut producer)?;
    Ok((out, producer.finished.take(), producer.ram_registered))
}

impl<'a, B, H, F> KeccakProducer<RecordedTranscript> for RealKeccakProducer<'a, B, H, F>
where
    B: ProverBackend<Error = ProveError>,
    H: FnOnce(&mut RecordedTranscript) -> Result<ProvingClaim<'a, B>, JointError>,
    F: FnOnce(&mut RecordedTranscript, ProvingClaim<'a, B>) -> Result<(Proof, Claims), JointError>,
{
    fn begin(
        &mut self,
        transcript: &mut RecordedTranscript,
        _vectors: &mut VectorProver,
    ) -> Result<u32, JointError> {
        let head = self.head.take().ok_or(JointError::Order)?;
        let start = transcript.events().len();
        self.claim = Some(head(transcript)?);
        self.head_trace = extract_events(&transcript.events()[start..], true);
        Ok(self.vector_draws)
    }

    fn lone_layer(
        &mut self,
        _layer: u8,
        transcript: &mut RecordedTranscript,
    ) -> Result<(), JointError> {
        let start = transcript.events().len();
        self.claim
            .as_mut()
            .ok_or(JointError::Order)?
            .prove_layer(transcript)
            .map_err(|e| JointError::Producer(e.to_string()))?;
        let (messages, samples) = extract_events(&transcript.events()[start..], false);
        self.completed
            .push(RecordedLayer::Lone { messages, samples });
        Ok(())
    }

    fn tick_prologue(
        &mut self,
        layer: u8,
        transcript: &mut RecordedTranscript,
    ) -> Result<(F128, [F128; 2]), JointError> {
        let start = transcript.events().len();
        let (product, alphas) = self
            .claim
            .as_mut()
            .ok_or(JointError::Order)?
            .tick_prologue(transcript)
            .map_err(|e| JointError::Producer(e.to_string()))?;
        let (messages, mut samples) = extract_events(&transcript.events()[start..], false);
        if samples.len() < 2 {
            return Err(JointError::Order);
        }
        samples.truncate(samples.len() - 2);
        self.active = Some((layer, messages, samples));
        let product = if self.faults.tamper_product_layer == Some(layer) {
            product + F128::from_raw(1)
        } else {
            product
        };
        Ok((product, alphas))
    }

    fn tick_round(
        &mut self,
        _layer: u8,
        prev: Option<F128>,
        round: usize,
    ) -> Result<KeccakRoundOutput, JointError> {
        if self.bound_final {
            return Err(JointError::Order);
        }
        self.claim
            .as_mut()
            .ok_or(JointError::Order)?
            .tick_round(prev, round)
            .map_err(|e| JointError::Producer(e.to_string()))
    }

    fn bind_tick_terminal(&mut self, _layer: u8, rho: F128) -> Result<BindReceipt, JointError> {
        if self.bound_final {
            return Err(JointError::Order);
        }
        self.claim
            .as_mut()
            .ok_or(JointError::Order)?
            .bind_tick_terminal(rho)
            .map_err(|e| JointError::Producer(e.to_string()))?;
        self.bound_final = true;
        Ok(BindReceipt)
    }

    fn tick_terminals(
        &mut self,
        layer: u8,
        transcript: &mut RecordedTranscript,
    ) -> Result<AbsorbedTriple, JointError> {
        if !self.bound_final {
            return Err(JointError::Order);
        }
        let start = transcript.events().len();
        self.claim
            .as_mut()
            .ok_or(JointError::Order)?
            .tick_terminals(transcript)
            .map_err(|e| JointError::Producer(e.to_string()))?;
        let (fields, _) = extract_events(&transcript.events()[start..], false);
        let mut values: [F128; 3] = fields.try_into().map_err(|_| JointError::Order)?;
        if self.faults.tamper_terminal_layer == Some(layer) {
            values[0] += F128::from_raw(1);
        }
        Ok(AbsorbedTriple { layer, values })
    }

    fn evaluate_terminal(
        &self,
        layer: u8,
        triple: &AbsorbedTriple,
        bound: &[F128],
    ) -> Result<F128, JointError> {
        let (active_layer, active_msgs, active_samples) =
            self.active.as_ref().ok_or(JointError::Order)?;
        if triple.layer != layer || *active_layer != layer {
            return Err(JointError::Order);
        }
        let mut msgs = self.head_trace.0.clone();
        let mut samples = VecDeque::from(self.head_trace.1.clone());
        for rec in &self.completed {
            match rec {
                RecordedLayer::Lone {
                    messages,
                    samples: s,
                } => {
                    msgs.extend_from_slice(messages);
                    samples.extend(s.iter().copied());
                }
                RecordedLayer::Shared {
                    prologue: (pm, ps),
                    terminals,
                    beta,
                    ..
                } => {
                    msgs.extend_from_slice(pm);
                    msgs.extend_from_slice(terminals);
                    samples.extend(ps.iter().copied());
                    samples.push_back(*beta);
                }
            }
        }
        msgs.extend_from_slice(active_msgs);
        samples.extend(active_samples.iter().copied());
        let mut ch = ShadowChallenger {
            samples,
            underflow: false,
        };
        let mut v_claim = gkr_verify_head(&mut ch, self.shape, self.output, &msgs)
            .map_err(|e| JointError::Producer(format!("{e:?}")))?;
        for rec in &self.completed {
            match rec {
                RecordedLayer::Lone { .. } => {
                    v_claim = v_claim
                        .verify_layer(&mut ch)
                        .map_err(|e| JointError::Producer(format!("{e:?}")))?;
                }
                RecordedLayer::Shared {
                    bound: prev_bound, ..
                } => {
                    let (mu, kappa, _) = v_claim
                        .layer_prologue(&mut ch)
                        .map_err(|e| JointError::Producer(format!("{e:?}")))?;
                    let terms = v_claim
                        .layer_terminals(&mut ch)
                        .map_err(|e| JointError::Producer(format!("{e:?}")))?;
                    let (pack, local) = prev_bound.split_at(v_claim.pack_segment_point().len());
                    let local_arr: &[F128; 11] =
                        local.try_into().map_err(|_| JointError::Geometry)?;
                    let (_, lanes, bit_pt) = v_claim
                        .layer_term(kappa, terms, local_arr)
                        .map_err(|e| JointError::Producer(format!("{e:?}")))?;
                    v_claim
                        .set_pack_segment_point(pack)
                        .map_err(|_| JointError::Geometry)?;
                    v_claim.layer_draw(&mut ch, mu, terms, &lanes, bit_pt);
                }
            }
        }
        let (_, kappa, _) = v_claim
            .layer_prologue(&mut ch)
            .map_err(|e| JointError::Producer(format!("{e:?}")))?;
        let old_pack_len = v_claim.pack_segment_point().len();
        if bound.len() != old_pack_len + 11 {
            return Err(JointError::Geometry);
        }
        let (pack, local) = bound.split_at(old_pack_len);
        let local_arr: &[F128; 11] = local.try_into().map_err(|_| JointError::Geometry)?;
        let (k_term, _, _) = v_claim
            .layer_term(kappa, triple.values, local_arr)
            .map_err(|e| JointError::Producer(format!("{e:?}")))?;
        if ch.underflow {
            return Err(JointError::Order);
        }
        Ok(eq(v_claim.pack_segment_point(), pack).map_err(|_| JointError::Geometry)? * k_term)
    }

    fn tick_beta(
        &mut self,
        layer: u8,
        sent: AbsorbedTriple,
        bound: &[F128],
        _selector: CheckedSelector,
        transcript: &mut RecordedTranscript,
    ) -> Result<(), JointError> {
        let (active_layer, pm, ps) = self.active.take().ok_or(JointError::Order)?;
        if sent.layer != layer || active_layer != layer {
            return Err(JointError::Order);
        }
        let start = transcript.events().len();
        self.claim
            .as_mut()
            .ok_or(JointError::Order)?
            .tick_beta(transcript)
            .map_err(|e| JointError::Producer(e.to_string()))?;
        let (_, samples) = extract_events(&transcript.events()[start..], false);
        let beta = *samples.first().ok_or(JointError::Order)?;
        self.completed.push(RecordedLayer::Shared {
            prologue: (pm, ps),
            terminals: sent.values,
            bound: bound.to_vec(),
            beta,
        });
        self.bound_final = false;
        Ok(())
    }

    fn tail_through_split(
        &mut self,
        generation: u64,
        transcript: &mut RecordedTranscript,
    ) -> Result<PendingRam, JointError> {
        let claim = self.claim.take().ok_or(JointError::Order)?;
        let tail = self.tail.take().ok_or(JointError::Order)?;
        self.finished = Some(tail(transcript, claim)?);
        Ok(PendingRam(generation))
    }

    fn register_ram(
        &mut self,
        pending: PendingRam,
        bridge: BridgeExit,
        _transcript: &mut RecordedTranscript,
    ) -> Result<(), JointError> {
        if self.ram_registered || pending.0 != bridge.generation() {
            return Err(JointError::Order);
        }
        self.ram_registered = true;
        Ok(())
    }
}
