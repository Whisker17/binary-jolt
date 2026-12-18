use super::compiled;
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::BitsCommitmentProver,
    optimized::source::SourcePreparation,
    prover::{backend::*, prove_admitted_in},
    stages::link::keccak::port_link::PortPartition,
    state::ProofScope,
};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::{
    commitment::BitsCommitmentScheme, grinding::VectorProver, program::ProgramMode,
    stages::link::keccak::Proof as KeccakNativeProof, statement::CheckedInputs,
    transcript::PreparedTranscript,
};
use rayon::ThreadPoolBuilder;
use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::sync_channel,
    },
    thread,
    time::Duration,
};

struct CountingShards(AtomicUsize);

impl ProvingBackend for CountingShards {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn keccak_port_shards_stream<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        channels: (&mut T, &mut VectorProver),
        wire: &mut Output,
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        let _ = self.0.fetch_add(1, Ordering::Relaxed);
        prove_link_shards_stream(partitions, events, channels, wire)
    }
}

// keep: (a) the public proof entry dispatches the shard override once, with the CPU proof bytes
#[test]
fn overridden_port_shards_run_once_and_keep_the_cpu_proof_bytes() {
    let prepared = compiled(ProgramMode::Committed);
    let backend = CountingShards(AtomicUsize::new(0));
    let proof = prove_admitted_in(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        None,
        &BinaryJoltBackend::optimized(),
        &backend,
        &Default::default(),
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap();
    assert_eq!(backend.0.load(Ordering::Relaxed), 1);
    assert_eq!(proof, prepared.prove().unwrap());
}

struct ResidentHashPreparation(AtomicBool);

impl ProvingBackend for ResidentHashPreparation {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn has_resident_ports<S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
        _proof: ProofScope,
    ) -> bool {
        self.0.swap(false, Ordering::Relaxed)
    }
}

// keep: (b) resident Keccak preparation must not deadlock a single-worker Rayon pool
#[test]
fn resident_hash_preparation_completes_on_one_worker_global_pool() {
    let _ = ThreadPoolBuilder::new().num_threads(1).build_global();
    let prepared = compiled(ProgramMode::Committed);
    let expected = prepared.prove().unwrap();
    let (tx, rx) = sync_channel(1);
    let helper = thread::spawn(move || {
        let (result, ()) = rayon::join(
            move || {
                assert!(rayon::current_thread_index().is_some());
                let backend = ResidentHashPreparation(AtomicBool::new(true));
                let proof = prove_admitted_in(
                    &prepared.preprocessing,
                    &prepared.statement,
                    &prepared.witness,
                    None,
                    &BinaryJoltBackend::optimized(),
                    &backend,
                    &Default::default(),
                    SourcePreparation::Cpu,
                    |_| {},
                );
                (proof, !backend.0.load(Ordering::Relaxed))
            },
            || (),
        );
        let _ = tx.send(result);
    });
    let (proof, entered_resident) = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("resident hash preparation deadlocked on a one-worker Rayon pool");
    helper.join().unwrap();
    assert!(entered_resident);
    assert_eq!(proof.unwrap(), expected);
}
