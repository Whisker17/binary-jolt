//! Prover driver for the five router cycle reductions and their attached links.
pub(crate) mod links;
pub(crate) mod ports;
#[cfg(not(target_os = "zkvm"))]
pub mod straddle;
use crate::recorder::{ClaimLayout, ClaimRecorder, StreamRecorder};
use crate::state::Host;
pub use links::PortLinkRecord;
use links::{LinkCells, LinkOutput, LinkSource};

use crate::backend::{delegate_kernels, BinaryJoltBackend};
use crate::error::BinaryJoltProverError;
use crate::optimized::routers::links::{LinkCycleTerms, RegisterCycleLinks};
use crate::optimized::routers::{
    RouterCycleBranchPrepare, RouterCycleComparePrepare, RouterCycleMemoryPrepare,
    RouterCycleShiftPrepare, RouterCycleVariantPrepare,
};
use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::prover::backend::CpuKernels;
use crate::prover::bigint::ResidentBigintBridge;
use crate::stages::link::ports::PortRecord;
use crate::stages::StageProver;
use crate::state::{BinaryProofState, HostMembers, MemberGroup, TakeHostedOutcomes};
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::grinding::{VectorChallenges, VectorProver};
use binary_jolt_verifier::proof::{BatchProof, LinkPresence, RouterCycleValues};
use binary_jolt_verifier::stages::router::cycles as router_cycles;
use binary_jolt_verifier::stages::router::cycles::ports::{PortLinkDraws, PortLinks};
use binary_jolt_verifier::stages::router::cycles::straddle::{StraddleDraws, StraddleFamilyValues};
use binary_jolt_verifier::stages::router::cycles::{verify::Inputs, Output};
use binary_jolt_verifier::stages::router::cycles::{
    RouterCycleBranch, RouterCycleCompare, RouterCycleMemory, RouterCycleShift, RouterCycleVariant,
    RouterCyclesBatchChallenges, RouterCyclesBatchInputClaims, RouterCyclesBatchInputPoints,
    RouterCyclesBatchOutputClaims, RouterCyclesBatchOutputPoints,
};
use binary_jolt_verifier::stages::router::slots::Output as RouterSlotsBatchOutput;
use binary_jolt_verifier::stages::spartan::lane::Output as SpartanOuterBatchOutput;
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_field::{JoltField, F128};
use jolt_kernels::KernelContext;
use jolt_kernels::{KernelSlots, PrepareKernelWithPlane};
use jolt_sumcheck::{CompressedSumcheckProof, SequentialRounds};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use std::sync::Arc;

pub use binary_jolt_verifier::stages::router::cycles::RouterCyclesBatchSumchecks;

#[derive(KernelSlots)]
pub struct RouterCyclesBatchKernels<F: JoltField, D: DigitWord = u64> {
    pub variant: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleVariant<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
    pub shift: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleShift<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
    pub memory: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleMemory<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
    pub compare: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleCompare<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
    pub branch: Box<
        dyn PrepareKernelWithPlane<F, RouterCycleBranch<F>, BinaryJoltPlane, BinaryProofState<D>>,
    >,
}
impl<D: DigitWord> Default for RouterCyclesBatchKernels<F128, D> {
    fn default() -> Self {
        Self {
            variant: Box::<RouterCycleVariantPrepare>::default(),
            shift: Box::<RouterCycleShiftPrepare>::default(),
            memory: Box::<RouterCycleMemoryPrepare>::default(),
            compare: Box::<RouterCycleComparePrepare>::default(),
            branch: Box::<RouterCycleBranchPrepare>::default(),
        }
    }
}

binary_jolt_verifier::router_cycles_batch_sumchecks_members!(impl_binary_stage_prover label="router.cycles", hosting=Some(Host::Cycles), driver={plane=BinaryJoltPlane, native_inc=|claims| claims.memory.inc,},);

/// Proves this batch from checked dimensions and verified upstream cells in low-variable-first order.
/// Concrete input conversion is shared with verification; invalid points or equations return a typed error.
pub fn prove<D: DigitWord, S: BitsCommitmentScheme, T: FieldTranscript<F128> + ProverTranscript>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<
        '_,
        F128,
        BinaryJoltBackend<F128, D>,
        BinaryJoltPlane,
        BinaryProofState<D>,
    >,
    transcript: (&mut T, &mut impl VectorChallenges<T>),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &RouterSlotsBatchOutput,
) -> Result<(BatchProof<RouterCycleValues>, Output), BinaryJoltProverError> {
    prove_with_ports(
        checked,
        kernels,
        transcript,
        spartan_outer,
        router_slots,
        None,
    )
}

/// Host or resident device record source for one port link in `router.cycles`.
pub enum PortLinkRecords {
    Host(Vec<PortLinkRecord>),
    Resident {
        family_id: usize,
        bridge: Arc<dyn ResidentBigintBridge>,
    },
}

/// The trace inputs of the port and straddle members of `router.cycles`.
pub struct LinkWitness<'a> {
    pub witness: BinaryWitnessView<'a>,
    /// Each port link's records, flag families then classes in key order;
    /// empty for a key without port links.
    pub records: Vec<PortLinkRecords>,
    /// The cycles that fetched an `ADVICE` row; read only by flag links.
    pub advice: &'a [usize],
    /// Each straddle family's records, loads then stores.
    pub straddles: &'a [Arc<Vec<PortRecord>>; 2],
    /// Public ranks in replay order, for linear-time sparse cycle support.
    pub straddle_order: [Vec<usize>; 2],
}

/// [`prove`] with the trace inputs for the port and straddle members.
pub fn prove_with_ports<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<
        '_,
        F128,
        BinaryJoltBackend<F128, D>,
        BinaryJoltPlane,
        BinaryProofState<D>,
    >,
    transcript: (&mut T, &mut impl VectorChallenges<T>),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &RouterSlotsBatchOutput,
    witness: Option<LinkWitness<'_>>,
) -> Result<(BatchProof<RouterCycleValues>, Output), BinaryJoltProverError> {
    let (transcript, vectors) = transcript;
    let prepared = prepare_router_cycles(
        checked,
        kernels,
        (transcript, vectors),
        spartan_outer,
        router_slots,
        witness,
    )?;
    prepared.prove_host(checked, kernels, transcript)
}

/// Draw all links before sending their inputs. The optional joined gather
/// has one derived input between the port and straddle links.
pub fn prove_with_ports_stream<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut Wire),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &RouterSlotsBatchOutput,
    witness: LinkWitness<'_>,
) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
    let prepared = prepare_router_cycles(
        checked,
        kernels,
        (
            transcript,
            &mut vectors.writing(|word| {
                wire.append("router.links", "nonce", &word.to_le_bytes());
            }),
        ),
        spartan_outer,
        router_slots,
        Some(witness),
    )?;
    prepared.prove_host_stream(checked, kernels, transcript, wire)
}

impl PreparedRouterCycles {
    /// Claim order for host recording and device replay.
    pub fn layout<S: BitsCommitmentScheme>(&self, checked: &CheckedInputs<'_, S>) -> ClaimLayout {
        let families = checked.families();
        let gather = families.has_integer_records()
            || families.has_bigint_records()
            || LinkPresence::of_families(families).binary
            || straddle::admitted(checked);
        cycle_layout(
            &self.batch,
            checked.port_links(),
            gather,
            self.straddle
                .as_ref()
                .map_or(0, |(_, families)| families.iter().flatten().count()),
        )
    }

    pub fn prove_host_stream<
        D: DigitWord,
        S: BitsCommitmentScheme,
        T: FieldTranscript<F128> + ProverTranscript,
    >(
        self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: &mut T,
        wire: &mut Wire,
    ) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
        let recorder = StreamRecorder::new(wire, "router.cycles").with_layout(self.layout(checked));
        let self_checks = kernels.session().prover_self_checks();
        let (claims, points) = self.batch.prove_stream(
            kernels,
            &mut SequentialRounds,
            &self.inputs,
            &self.points,
            &self.challenges,
            recorder,
            transcript,
            self_checks,
        )?;
        self.finish_stream(checked, kernels, claims, points)
    }
}

/// Native inputs and the registration state used to assemble the router output.
/// After preparation, take `router.cycles` hosted members from the kernel context.
pub struct PreparedRouterCycles {
    pub batch: RouterCyclesBatchSumchecks<F128>,
    pub inputs: RouterCyclesBatchInputClaims<F128>,
    pub points: RouterCyclesBatchInputPoints<F128>,
    pub challenges: RouterCyclesBatchChallenges<F128>,
    port_draws: PortLinkDraws,
    straddle: Option<(StraddleDraws, [Option<StraddleFamilyValues>; 2])>,
}

impl PreparedRouterCycles {
    /// Port link challenges drawn ahead of the hosted `router.cycles` batch.
    pub fn port_draws(&self) -> &PortLinkDraws {
        &self.port_draws
    }
}

/// Draws the native and attachment challenges and queues all hosted members
/// in wire order, before any native or hosted sumcheck rounds.
pub fn prepare_router_cycles<
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    transcript: (&mut T, &mut impl VectorChallenges<T>),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &RouterSlotsBatchOutput,
    witness: Option<LinkWitness<'_>>,
) -> Result<PreparedRouterCycles, BinaryJoltProverError> {
    let (transcript, vectors) = transcript;
    let Inputs {
        batch,
        claims: inputs,
        points,
    } = router_cycles::verify::from_upstream(checked, spartan_outer, router_slots)?;
    let (challenges, port_draws, straddle_draws) =
        router_cycles::verify::draw_links(checked, &batch, transcript, vectors)?;
    let links = checked.port_links();
    let has_straddles = straddle::admitted(checked);
    let mut straddles = None;
    // Port links and admitted straddle links read the same cycle cells.
    // On a device-resident witness without host `bits`/`host_replay_trace`,
    // `LinkCells::new_or_device` still registers all port/straddle `LinkGroup`s
    // and `RegisterCycleLinks` for GPU compilation without touching host rows.
    let mut attached = None;
    let mut records = Vec::new();
    if let Some(link) = witness.filter(|_| !links.is_empty() || has_straddles) {
        if has_straddles {
            straddles = Some((link.straddles, link.straddle_order));
        }
        let r_bit = router_slots.x.get(..6).ok_or_else(straddle::shape)?;
        let cells = LinkCells::new_or_device(checked, (kernels.session(), link.witness), r_bit)?;
        let advice = if links.is_empty() {
            &[][..]
        } else {
            records = link.records;
            link.advice
        };
        attached = Some(
            LinkCycleTerms::new(cells, advice)
                .map_err(|error| BinaryJoltProverError::Prover(error.into()))?,
        );
    }
    if !links.is_empty() {
        let attached = attached.as_mut().ok_or_else(straddle::shape)?;
        ports::host((links, &port_draws), &records, attached, kernels)?;
    }
    let straddles = straddles
        .zip(straddle_draws)
        .map(|((records, order), draws)| {
            straddle::prepare((records, attached.as_mut()), &order, draws)
        })
        .transpose()?;
    if let Some(attached) = attached.filter(|attached| !attached.is_empty()) {
        kernels
            .apply_state(RegisterCycleLinks(attached))
            .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    }
    let straddle = straddles.map(|(prepared, members)| {
        kernels.apply_state(HostMembers {
            group: MemberGroup::Straddles,
            members,
        });
        prepared
    });
    Ok(PreparedRouterCycles {
        batch,
        inputs,
        points,
        challenges,
        port_draws,
        straddle,
    })
}

fn cycle_layout(
    batch: &RouterCyclesBatchSumchecks<F128>,
    links: &PortLinks,
    gather: bool,
    straddles: usize,
) -> ClaimLayout {
    // The five native router inputs are the folds sent by router.slots.
    let links_end = 5 + links.flags.len() + links.classes.len();
    let start = links_end + usize::from(gather);
    let mut recorder = ClaimLayout::derived_inputs()
        .send_inputs(5..links_end)
        .send_inputs(start..start + straddles);

    let native = batch.output_claim_count();
    let mut owns_inc = batch.memory.sends_inc();
    // Port registers, Advice and Imm reuse the native cells. Flag counts
    // are weights in the port relation and are transmitted at their slots.
    let slots = links
        .flags
        .iter()
        .flat_map(|link| link.output_slots())
        .chain(links.classes.iter().flat_map(|link| link.output_slots()));
    for (index, slot) in slots.enumerate() {
        match slot {
            LinkOutput::Weight(_) => continue,
            LinkOutput::Source(LinkSource::Inc) if !owns_inc => {
                owns_inc = true;
                continue;
            }
            LinkOutput::Source(_) => {}
        }
        let at = native + index;
        recorder = recorder.skip_outputs(at..at + 1);
    }
    recorder
}

impl PreparedRouterCycles {
    /// Runs the CPU rounds after preparation has drawn the prelude and queued the hosted members.
    pub fn prove_host<
        D: DigitWord,
        S: BitsCommitmentScheme,
        T: FieldTranscript<F128> + ProverTranscript,
    >(
        self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut KernelContext<
            '_,
            F128,
            BinaryJoltBackend<F128, D>,
            BinaryJoltPlane,
            BinaryProofState<D>,
        >,
        transcript: &mut T,
    ) -> Result<(BatchProof<RouterCycleValues>, Output), BinaryJoltProverError> {
        let self_checks = kernels.session().prover_self_checks();
        let proved = self.batch.prove_with_self_checks(
            kernels,
            &mut SequentialRounds,
            &self.inputs,
            &self.points,
            &self.challenges,
            ClaimRecorder::with_layout(self.layout(checked)),
            transcript,
            self_checks,
        )?;
        self.finish(
            checked,
            kernels,
            proved.recorded.proof,
            proved.output_claims,
            proved.output_points,
        )
    }

    /// Assembles the wire and downstream outputs after the backend publishes
    /// the hosted outcomes in their original queue order.
    pub fn finish<D: DigitWord, S: BitsCommitmentScheme>(
        self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        rounds: CompressedSumcheckProof<F128>,
        claims: RouterCyclesBatchOutputClaims<F128>,
        points: RouterCyclesBatchOutputPoints<F128>,
    ) -> Result<(BatchProof<RouterCycleValues>, Output), BinaryJoltProverError> {
        let (values, output) = self.finish_stream(checked, kernels, claims, points)?;
        Ok((BatchProof { rounds, values }, output))
    }

    /// Retain link cells for the later coverage and bytecode equations.
    pub fn finish_stream<D: DigitWord, S: BitsCommitmentScheme>(
        self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        claims: RouterCyclesBatchOutputClaims<F128>,
        points: RouterCyclesBatchOutputPoints<F128>,
    ) -> Result<(RouterCycleValues, Output), BinaryJoltProverError> {
        let links = checked.port_links();
        let Self {
            inputs,
            port_draws,
            straddle,
            ..
        } = self;
        let mut values = router_cycles::verify::values(&claims, &inputs);
        values.ports = ports::finish(links, &values, kernels)?;
        let straddle = straddle
            .map(|(draws, families)| {
                let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::Straddles));
                if outcomes.len() != families.iter().flatten().count() {
                    return Err(straddle::shape());
                }
                let counts = [claims.variant.straddle_load, claims.variant.straddle_store];
                straddle::output(families, &outcomes, counts).map(|values| (draws, values))
            })
            .transpose()?;
        values.straddle = straddle.as_ref().map(|(_, values)| values.clone());
        let output = Output {
            claims,
            points,
            straddle,
            ports: port_draws,
            reflected: None,
            port_inc_link: values.ports.inc_link,
        };
        Ok((values, output))
    }
}

pub use prepare_router_cycles as prepare_router_cycles_device;

binary_jolt_verifier::router_cycles_batch_sumchecks_members!(delegate_kernels stage=router_cycles,);

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::Layout;
    use binary_jolt_verifier::{
        stages::router::cycles::ports::{ClassLink, PortRegister},
        transcript::recorded_fixture,
    };
    use jolt_sumcheck::SumcheckRecorder;
    use std::error::Error;

    // keep: (d) The first port transmits Inc, and a joined gather skips one input.
    #[test]
    fn cycle_stream_sends_link_cells_once() -> Result<(), Box<dyn Error>> {
        let links = PortLinks {
            flags: vec![],
            classes: vec![ClassLink {
                family: 1,
                registers: vec![PortRegister::Rs1],
                record_bits: 1,
            }],
        };
        let layout = Layout::new(8, 10, 0)?;
        let batch = RouterCyclesBatchSumchecks::for_geometry(3, &layout)?;
        for joined in [false, true] {
            let native = batch.output_claim_count();
            let gather = 6;
            let inputs: Vec<_> = (0..gather + usize::from(joined) + 2)
                .map(|i| F128::from_raw(i as u128))
                .collect();
            let outputs: Vec<_> = (0..native + 6)
                .map(|i| F128::from_raw(i as u128 + 100))
                .collect();
            let mut transcript = recorded_fixture(b"cycle-cell-order");
            let mut wire = Wire::default();
            let mut recorder = StreamRecorder::new(&mut wire, "router.cycles")
                .with_layout(cycle_layout(&batch, &links, joined, 2));
            recorder.absorb_input_claims(&inputs, &mut transcript);
            let _ = recorder.finish(&outputs, &mut transcript)?;
            let mut expected = Wire::default();
            expected.fields("links", &inputs[5..gather]);
            expected.fields("straddles", &inputs[gather + usize::from(joined)..]);
            expected.fields("native, class weight and Inc", &outputs[..native + 2]);
            expected.fields("gather and straddles", &outputs[native + 3..]);
            assert_eq!(wire.into_bytes(), expected.into_bytes());
        }
        Ok(())
    }
}
