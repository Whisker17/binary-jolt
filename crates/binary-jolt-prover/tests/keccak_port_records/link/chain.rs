//! Bytecode-hosted Keccak link replay through the memory batches and port wire.

use super::{transcript, Early};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::plane::{BinaryJoltPlane, BinaryJoltWitness, TraceRef, WitnessTraceRef};
use binary_jolt_prover::prover::backend::PortPartition;
use binary_jolt_prover::prover::{CpuBackend, ProverPreprocessing};
use binary_jolt_prover::stages::link::keccak::framework::KeccakChain;
use binary_jolt_prover::stages::{memory, router, spartan};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_prover::test_programs::{program_fixture, Program};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{
    PhaseNonces, PhaseSite, PlannedPhase, VectorProver, VectorVerifier,
};
use binary_jolt_verifier::proof::{
    BatchProof, BytecodeAddressValues, ImageBatchProof, ReadCheckingValues, ValEvaluationValues,
};
use binary_jolt_verifier::stages::link::keccak::framework as verifier;
use binary_jolt_verifier::stages::link::keccak_port::link::{EarlyLink, KeccakPortProof};
use binary_jolt_verifier::stages::memory::bytecode::verify as bytecode_verify;
use binary_jolt_verifier::stages::memory::image::verify as image_verify;
use binary_jolt_verifier::stages::memory::read::verify as read_verify;
use binary_jolt_verifier::stages::memory::value::verify::{
    self as value_verify, SnapshotEvaluations,
};
use binary_jolt_verifier::stages::router::cycles::verify::Output as RouterCycles;
use binary_jolt_verifier::stages::router::slots::verify::Output as RouterSlots;
use binary_jolt_verifier::statement::{CheckedInputs, KeccakPortFamily, Statement};
use binary_jolt_verifier::sumcheck::RoundEvidence;
use binary_jolt_verifier::transcript::RecordedTranscript;
use jolt_field::{One, F128};
use jolt_kernels::KernelContext;
use jolt_transcript::FieldTranscript;

type Kernels<'a> =
    KernelContext<'a, F128, BinaryJoltBackend<F128>, BinaryJoltPlane, BinaryProofState>;

/// The counting loop at the guest's `log T`, which hosts `memory.bytecode`:
/// that batch reads the router shapes and claims a port fixture lacks.
struct Host {
    preprocessing: ProverPreprocessing<TransparentBits>,
    statement: Statement,
    witness: BinaryJoltWitness,
}

/// The host's proof from `memory.read` on: the transcript and vector state
/// it starts from, the router outputs it reads, its memory batches, the port
/// payload and the transcript's next challenge.
struct Hosted {
    start: RecordedTranscript,
    nonces: PhaseNonces,
    slots: RouterSlots,
    cycles: RouterCycles,
    read: BatchProof<ReadCheckingValues>,
    image: ImageBatchProof,
    value: BatchProof<ValEvaluationValues>,
    bytecode: BatchProof<BytecodeAddressValues>,
    port: KeccakPortProof,
    challenge: F128,
}

impl Host {
    fn new(log_T: usize) -> Self {
        let (statement, preprocessing, witness) =
            program_fixture(Program::CountingLoop, log_T as u8);
        Self {
            preprocessing,
            statement,
            witness,
        }
    }

    fn checked(&self) -> CheckedInputs<'_, TransparentBits> {
        let log_K_ram = self.witness.layout().log_K_ram() as u8;
        CheckedInputs::of_statement(
            &self.preprocessing,
            &self.statement,
            self.witness.trace_exponent().unwrap(),
            log_K_ram,
            self.witness.final_pc(),
        )
        .unwrap()
    }

    fn trace(&self) -> TraceRef<'_, u64> {
        let WitnessTraceRef::Narrow(trace) = self.witness.trace() else {
            panic!("the counting loop fits 64-bit digits");
        };
        trace
    }

    /// Batches `spartan.outer` and the two routers on a fresh transcript.
    fn upstream<'a>(
        &'a self,
        checked: &CheckedInputs<'_, TransparentBits>,
        backend: &'a BinaryJoltBackend<F128>,
    ) -> (Kernels<'a>, RecordedTranscript, RouterSlots, RouterCycles) {
        let routes = self.preprocessing.verifier();
        let routes = routes.route_tensors(self.witness.layout(), false).unwrap();
        let state = self
            .preprocessing
            .statics()
            .proof_state(self.trace(), &routes);
        let plane = Box::new(self.trace().plane_view());
        let mut kernels = KernelContext::with_plane(backend, plane, state.unwrap());
        let mut prover = transcript();
        let plan = checked
            .phase_plan()
            .unwrap()
            .into_iter()
            .filter(|phase| phase.site() == PhaseSite::F2)
            .collect();
        let mut vectors = VectorProver::for_statement(plan);
        let (_, spartan_outer_output) =
            spartan::lane::prove(checked, &mut kernels, &mut prover, &mut vectors).unwrap();
        let (_, slots) =
            router::slots::prove(checked, &mut kernels, &mut prover, &spartan_outer_output)
                .unwrap();
        let (_, cycles) = router::cycles::prove(
            checked,
            &mut kernels,
            (&mut prover, &mut vectors),
            &spartan_outer_output,
            &slots,
        )
        .unwrap();
        let _ = vectors.finish().unwrap();
        (kernels, prover, slots, cycles)
    }

    fn phases(
        checked: &CheckedInputs<'_, TransparentBits>,
        early: &Early,
    ) -> Result<Vec<PlannedPhase>, BinaryJoltVerifierError> {
        let mut plan = early.native_plan();
        plan.extend(
            checked.phase_plan()?.into_iter().filter(|phase| {
                matches!(phase.site(), PhaseSite::Output | PhaseSite::RegisterRead)
            }),
        );
        plan.extend(early.record_plan());
        Ok(plan)
    }

    /// The memory batches with `early`'s chain hosted by `memory.bytecode`,
    /// then the port tail, on the upstream transcript.
    fn prove(&self, early: &Early, link: &EarlyLink<'_>) -> Hosted {
        let checked = self.checked();
        let backend = BinaryJoltBackend::optimized();
        let (mut kernels, mut prover, slots, cycles) = self.upstream(&checked, &backend);
        let mut vectors = VectorProver::for_statement(Self::phases(&checked, early).unwrap());
        let start = prover.fork();
        let records = &early.records;
        let mut chain = KeccakChain::port(
            vec![PortPartition {
                shape: &early.shape,
                geometry: &early.geometry,
                records,
            }],
            &early.traced.events,
            (&mut prover, &mut vectors),
            &CpuBackend,
        )
        .unwrap();
        let (r_bit, r_3) = (link.r_bit, link.r_3);
        let read = memory::read::prove_with_ports(
            &checked,
            &mut kernels,
            &mut prover,
            &mut vectors,
            &slots,
            slots.memory.clone(),
            &cycles,
        )
        .unwrap();
        let (image, memory_image_output) =
            memory::image::prove(&checked, &mut kernels, &mut prover, &slots, &read.output)
                .unwrap();
        let (value, memory_value_output) = memory::value::prove_with_snapshots(
            &checked,
            &mut kernels,
            &mut prover,
            &slots,
            &read.output,
            Some(&memory_image_output),
            &SnapshotEvaluations::default(),
        )
        .unwrap();
        let (bytecode, _) = memory::bytecode::prove_hosting(
            &checked,
            &mut kernels,
            &mut prover,
            &slots,
            &cycles,
            &read.output,
            &memory_value_output,
            |prover, kernels| {
                chain.prepare_host(
                    std::slice::from_ref(link),
                    r_bit,
                    r_3,
                    prover,
                    &mut vectors,
                    kernels,
                )
            },
        )
        .unwrap();
        chain.finish_host(r_3, &mut kernels).unwrap();
        let (port, _) = chain.finish().unwrap();
        Hosted {
            start,
            nonces: vectors.finish().unwrap(),
            slots,
            cycles,
            read: read.proof,
            image,
            value,
            bytecode,
            port,
            challenge: prover.challenge().unwrap(),
        }
    }

    /// The verifier's memory batches and tail of `hosted` with `port` as the
    /// payload, returning the transcript's next challenge.
    fn verify(
        &self,
        early: &Early,
        link: &EarlyLink<'_>,
        hosted: &Hosted,
        port: &KeccakPortProof,
    ) -> Result<F128, BinaryJoltVerifierError> {
        let checked = self.checked();
        let mut transcript = hosted.start.fork();
        let mut vectors =
            VectorVerifier::planned(hosted.nonces.clone(), Self::phases(&checked, early)?);
        let tables = [KeccakPortFamily {
            shape: early.shape.clone(),
            rects: early.geometry.port().rects.clone(),
        }];
        let mut chain = verifier::KeccakChain::port(
            &tables,
            std::slice::from_ref(&early.geometry),
            port,
            (&mut transcript, &mut vectors),
        )?;
        let (r_bit, r_3, slots) = (link.r_bit, link.r_3, &hosted.slots);
        let read = read_verify::verify(
            &checked,
            &hosted.read,
            &mut transcript,
            &mut vectors,
            slots,
            &hosted.cycles,
        )?;
        let memory_read_output = &read;
        let memory_image_output = image_verify::verify(
            &checked,
            &hosted.image,
            &mut transcript,
            slots,
            memory_read_output,
        )?;
        let memory_value_output = value_verify::verify_with_advice(
            &checked,
            &hosted.value.values,
            RoundEvidence::Owned(&hosted.value.rounds),
            &mut transcript,
            slots,
            memory_read_output,
            Some(&memory_image_output),
            &SnapshotEvaluations::default(),
            Default::default(),
            |_, _| None,
        )?;
        let (_, endpoints) = bytecode_verify::verify_hosting_with_rounds(
            &checked,
            &hosted.bytecode.values,
            RoundEvidence::Owned(&hosted.bytecode.rounds),
            &mut transcript,
            bytecode_verify::from_upstream(
                &checked,
                slots,
                &hosted.cycles,
                memory_read_output,
                &memory_value_output,
                None,
            )?,
            |transcript| {
                chain.prepare_host(
                    std::slice::from_ref(link),
                    r_bit,
                    r_3,
                    transcript,
                    &mut vectors,
                )
            },
        )?;
        chain.finish_host(r_3, &endpoints)?;
        let _claims = chain.finish()?;
        Ok(transcript.challenge().unwrap())
    }
}

// keep: (e) the Bytecode-hosted early link binds the port address and the next challenge
#[test]
fn keccak_port_link_proves_in_bytecode() {
    let mut early = Early::new();
    let host = Host::new(early.traced.log_T);
    let checked = host.checked();
    let backend = BinaryJoltBackend::optimized();
    let (_, _, slots, cycles) = host.upstream(&checked, &backend);
    early.r_bit = slots.x[..6].to_vec();
    early.r_3 = cycles.r_3().to_vec();
    let inputs = early.inputs(&early.records);
    let link = early.link(&inputs);
    let hosted = host.prove(&early, &link);
    let verify = |port: &_| host.verify(&early, &link, &hosted, port);
    assert_eq!(verify(&hosted.port).unwrap(), hosted.challenge);
    let mut perturbed = hosted.port.clone();
    perturbed.records[0].address += F128::one();
    assert!(verify(&perturbed).is_err());
}
