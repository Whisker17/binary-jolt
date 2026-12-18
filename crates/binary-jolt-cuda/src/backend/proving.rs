//! Dispatch each proof stage through its bound CUDA session.

use super::pcs::CompactCommitInput;
use super::*;
use crate::device::schedule::preparation_pool;
use crate::device::whir::FoldedAuxiliaryOracle;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_prover::plane::{CompactIngressInputs, CycleReader};
use binary_jolt_prover::prover::backend::{
    KeccakNativeProof, KeccakProverError, PortPartition, RoutedClaims,
};
use binary_jolt_prover::prover::{
    dispose_panic_payload, latch_warm_teardown, latch_warm_teardown_join,
    record_warm_teardown_fault,
};
use binary_jolt_prover::stages::link::keccak::port_link::{self, ShardDraws};
use binary_jolt_verifier::grinding::VectorChallenges;
use std::io::Result as IoResult;
use std::thread::ScopedJoinHandle;

const OVERLAP_PREBUILD_PANIC: &str = "expansion prebuild overlap worker panicked";

fn join_overlap_prebuild(
    worker: ScopedJoinHandle<'_, ()>,
    strict_teardown: bool,
) -> Result<(), &'static str> {
    if !strict_teardown {
        let _ = worker.join();
        return Ok(());
    }
    let join_latch = latch_warm_teardown_join();
    match worker.join() {
        Ok(()) => {
            if let Some(latch) = join_latch {
                latch.release();
            }
            Ok(())
        }
        Err(payload) => {
            latch_warm_teardown(true);
            record_warm_teardown_fault(|| OVERLAP_PREBUILD_PANIC.to_owned());
            dispose_panic_payload(payload);
            Err(OVERLAP_PREBUILD_PANIC)
        }
    }
}

pub(super) type OverlapPrebuildSlot<T> = Arc<Mutex<Option<T>>>;
pub(super) type OverlapPrebuildJob<'s, T> = (ScopedJoinHandle<'s, ()>, OverlapPrebuildSlot<T>);

pub(super) struct OverlapPrebuildGuard<'s, T> {
    worker: Option<ScopedJoinHandle<'s, ()>>,
    ready: Option<OverlapPrebuildSlot<T>>,
    strict_teardown: bool,
}

impl<'s, T> OverlapPrebuildGuard<'s, T> {
    pub(super) fn new(strict_teardown: bool) -> Self {
        Self {
            worker: None,
            ready: None,
            strict_teardown,
        }
    }

    pub(super) fn set(&mut self, job: Option<OverlapPrebuildJob<'s, T>>) {
        if let Some((worker, ready)) = job {
            self.worker = Some(worker);
            self.ready = Some(ready);
        } else {
            self.worker = None;
            self.ready = None;
        }
    }

    pub(super) fn is_some(&self) -> bool {
        self.worker.is_some()
    }

    pub(super) fn try_take_ready(&self) -> Option<T> {
        self.ready
            .as_ref()?
            .try_lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    pub(super) fn finish(&mut self) -> Result<Option<T>, &'static str> {
        let Some(worker) = self.worker.take() else {
            return Ok(None);
        };
        let ready = self.ready.take();
        if !self.strict_teardown {
            return Ok(worker.join().ok().and_then(|()| {
                ready.and_then(|slot| slot.lock().unwrap_or_else(PoisonError::into_inner).take())
            }));
        }
        let joined = join_overlap_prebuild(worker, true);
        let prebuilt =
            ready.and_then(|slot| slot.lock().unwrap_or_else(PoisonError::into_inner).take());
        joined.map(|()| prebuilt)
    }
}

impl<T> Drop for OverlapPrebuildGuard<'_, T> {
    fn drop(&mut self) {
        if !self.strict_teardown {
            return;
        }
        if let Some(worker) = self.worker.take() {
            latch_warm_teardown(true);
            let _ = join_overlap_prebuild(worker, true);
        }
    }
}

pub(super) fn spawn_prebuild<'s, T>(
    spawn: impl FnOnce() -> IoResult<ScopedJoinHandle<'s, T>>,
) -> Option<ScopedJoinHandle<'s, T>> {
    // The new thread needs global Rayon while its caller waits at join.
    if rayon::current_thread_index().is_some() {
        return None;
    }
    spawn().ok()
}

impl CudaSession<'_> {
    fn device_shards<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        channels: (&mut T, ShardDraws<'_, impl VectorChallenges<T>>),
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        #[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
        {
            use super::bitz::shared::Kernels;
            let mut receipt = None;
            let proof = port_link::prove_device_shards(
                partitions,
                events,
                channels,
                |shape, inputs, point| Kernels::seed(self, shape, inputs, point, &mut receipt),
            )?;
            if receipt.is_none() {
                return Err(device(BitzError::ScheduleReceipt).into());
            }
            Ok(proof)
        }
        #[cfg(not(any(feature = "cuda", all(test, feature = "test-utils"))))]
        {
            let _ = (partitions, events, channels);
            self.invalidate_strict_bigint();
            Err(device(CapabilityMiss::Stage {
                stage: "keccak.gkr",
            })
            .into())
        }
    }
}

impl ProvingBackend for CudaSession<'_> {
    fn continuation_snapshots(&self) -> Option<&dyn ContinuationSnapshots> {
        if let Some(oracles) = self.oracles {
            return oracles.continuation_snapshots();
        }
        if self.shape.is_release_oracle() {
            return Some(self);
        }
        self.shape
            .continuation_snapshot_slots()
            .map(|_| self as &dyn ContinuationSnapshots)
    }

    type Oracle<S: BitsCommitmentProver> = CudaOracle<S>;
    type Resident = CudaResidentRows;

    fn prepare_batch_replay<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        witness: BinaryWitnessView<'_>,
        rows: &Arc<[BitsRow]>,
    ) -> Result<Option<ResidentRowHandle>, BinaryJoltProverError> {
        let TraceSource::Replay(source) = &self.source else {
            return Ok(None);
        };
        let foreign = || device(PreparationError::ForeignTicket);
        let ticket = source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .ok_or_else(foreign)?;
        let (binding, mut ticket) = ticket
            .downcast_bound::<ResidentSourceTicket>()
            .map_err(|_| foreign())?;
        let cut = checked.continuation().map(|header| header.index());
        if binding != SourceTicketBinding::from_checked(checked)?
            || ticket.replay.cut != u64::from(cut.unwrap_or_default())
            || ticket.mixed_stream.cut_index as u64 != ticket.replay.cut
            || ticket.replay.incoming_digest
                != checked
                    .continuation()
                    .and_then(|header| header.snapshot_in())
                    .map_or([0; 32], |snapshot| snapshot.root())
            || witness.layout() != checked.layout()
        {
            return Err(foreign());
        }
        ticket.verify_binding(binding).map_err(device)?;
        self.shape
            .check_strict_release_binding(checked)
            .map_err(device)?;
        virtual_operand_capability(checked.families()).map_err(device)?;
        self.bind_whir_program(checked)?;
        let plan = ticket.replay.layout.plan();
        let expected = ReplayPlan::new(
            binding.log_t,
            binding.address_bits as usize,
            checked.port_plan(),
            checked.port_families(),
            plan.population(),
        )
        .map_err(device)?;
        if expected.recipes() != plan.recipes() {
            return Err(foreign());
        }
        let batch = ReplayAdmission {
            scope: proof,
            rows: Arc::downgrade(rows),
            admission: Arc::downgrade(checked.shared_io()),
            program: *checked.preprocessing().program().binding_digest(),
            image: checked.preprocessing().key().is_some() && !checked.role().has_input(),
        };
        self.release_retired_front();
        drop(
            self.staged
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take_if(|rows| rows.can_replace()),
        );
        // The batch allocates its scope after the source ticket is issued.
        ticket.replay.proof = proof;
        let classes = ticket
            .m_buffers
            .as_ref()
            .map(|buffers| buffers.class_table.clone());
        let (lease, replay) = self.replay_cut(*ticket, Some(batch)).map_err(device)?;
        let expanded = ExpandedTrace::from_replay(
            replay,
            classes,
            witness,
            self.stream.as_ref(),
            lease.share_rows(),
        )
        .map_err(device)?;
        let history = lease.replayed().history();
        self.reserve_replay_invocation(proof, history.invocation());
        let dimensions = history.crossing_dimensions();
        if dimensions.map(|entry| entry.map(|(log, _)| log))
            != checked.families().straddle_records()
        {
            return Err(foreign());
        }
        self.publish_history_crossings(
            history.identity(),
            history.invocation(),
            dimensions,
            history,
            &expanded,
        )
        .map_err(device)?;
        self.release_completions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record_cut_started(lease.generation().0, checked.families().clone(), None);
        let mut lease = ResidentTraceLease::from_row_lease(
            &self.context,
            &self.resident_session_binding(),
            lease,
        )
        .map_err(device)?;
        lease.expanded = Some(expanded);
        Ok(Some(lease.into_handle()))
    }

    fn prepare_resident_source(
        &self,
        ticket: SourceTicket,
    ) -> Result<ResidentRowHandle, BinaryJoltProverError> {
        let (binding, ticket) = ticket
            .downcast_bound::<ResidentSourceTicket>()
            .map_err(|_| device(PreparationError::ForeignTicket))?;
        ticket.verify_binding(binding).map_err(device)?;
        let lease = self.prepare_resident_cut(*ticket).map_err(device)?;
        Ok(ResidentRowHandle::new(lease))
    }

    fn has_resident_k2_headers<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
    ) -> bool {
        self.for_proof(checked).is_ok_and(|session| {
            session.is_resident_proof() || session.has_resident_k2_source(proof)
        })
    }

    fn has_resident_ports<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
    ) -> bool {
        self.for_proof(checked).is_ok_and(|session| {
            session.bind_scope(proof).is_ok()
                && session
                    .shape
                    .memory_layouts_for(checked.families())
                    .covers_hosted_ports(checked)
        })
    }

    fn uses_device_memory_prefix<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
    ) -> bool {
        cfg!(feature = "cuda") && self.has_resident_ports(checked, proof)
    }

    fn resident_k2_addresses<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        links: &[EarlyLink<'_>],
    ) -> Result<Option<Vec<(F128, usize)>>, BinaryJoltProverError> {
        self.for_proof(checked)?
            .k2_addresses(checked.families(), proof, links)
    }

    fn prepare_integer_trace<D: DigitWord>(
        &self,
        kernels: &CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        if self.is_strict() && self.shape.has_bitz_layouts() {
            let native = witness.bits().map_err(device)?;
            let proof = self.scoped(|binding| {
                binding
                    .rows
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .is_some_and(|rows| ptr::eq(rows.as_ptr(), native.as_ptr()))
            })?;
            if proof.is_resident_proof() {
                let scope = kernels.session().proof_scope();
                if !self
                    .expanded
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_ref()
                    .is_some_and(|trace| trace.belongs_to_proof(scope))
                {
                    return Err(device(FoldedWhirError::Binding));
                }
                return proof.bind_scope(scope);
            }
            return proof.track(Stage::Expand, || {
                proof.bind_scope(kernels.session().proof_scope())?;
                let mut slot = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
                drop(slot.take());
                let missing = || {
                    device(CapabilityMiss::Stage {
                        stage: "trace.expand",
                    })
                };
                let staged = self.rows_for_expansion(native).ok_or_else(missing)?;
                let expanded = self
                    .measure(4, || {
                        proof.expand_trace(kernels, witness, native, staged, None)
                    })?
                    .ok_or_else(missing)?;
                *slot = Some(expanded);
                self.record(4);
                Ok(())
            });
        }
        Ok(())
    }

    fn keccak_port_shards<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        if !self.is_strict() {
            return port_link::prove_link_shards(partitions, events, (transcript, vectors));
        }
        self.device_shards(
            partitions,
            events,
            (transcript, ShardDraws::Component(vectors)),
        )
    }

    fn keccak_port_shards_stream<T: PreparedTranscript>(
        &self,
        partitions: &[PortPartition<'_>],
        events: &RamPortEvents,
        (transcript, vectors): (&mut T, &mut VectorProver),
        wire: &mut WireOutput,
    ) -> Result<(KeccakNativeProof, RoutedClaims), KeccakProverError> {
        if !self.is_strict() {
            return port_link::prove_link_shards_stream(
                partitions,
                events,
                (transcript, vectors),
                wire,
            );
        }
        self.device_shards(
            partitions,
            events,
            (
                transcript,
                ShardDraws::<VectorProver>::Stream(vectors, wire),
            ),
        )
    }

    fn with_outer_preparation<S: BitsCommitmentScheme, R>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        witness: BinaryWitnessView<'_>,
        prove: impl FnOnce() -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        if !self.is_strict() || self.shape.outer_layout().is_none() {
            return prove();
        }
        let pool = preparation_pool().map_err(device)?;
        let layout = witness.layout();
        let rows = witness.bytecode().rows();
        let ports = witness.ram_port_events();
        let upload = self
            .shape
            .router_layouts_for(checked.families())
            .crossings
            .as_ref()
            .filter(|_| {
                layout.configuration().zicclsm() && self.crossing_maps_for(proof).is_none()
            });
        let mut crossings = None;
        let run = pool.in_place_scope(|tasks| {
            if let Some(cache) = self.stream.as_deref() {
                tasks.spawn(move |_| outer::prepare_descriptor(cache, layout, rows));
            }
            if let Some(upload) = upload {
                let output = &mut crossings;
                tasks.spawn(move |_| {
                    let _span = tracing::info_span!("cuda.outer.crossing_input").entered();
                    *output = upload.prepare_input(ports).ok();
                });
            }
            prove()
        })?;
        if let Some(input) = crossings {
            let mut slot = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(trace) = slot.as_mut().filter(|trace| trace.belongs_to_proof(proof)) {
                let slot = trace
                    .crossing_input
                    .get_mut()
                    .unwrap_or_else(PoisonError::into_inner);
                *slot = Some(input);
            }
        }
        Ok(run)
    }

    fn prove_bitz<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        input: BitzInput<'_>,
        transcript: &mut T,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        self.prove_bitz_stream(checked, input, transcript, &mut WireOutput::default())
    }

    fn prove_bitz_stream<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        input: BitzInput<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let admitted = AdmittedArithmetic::from_checked(checked).map_err(device)?;
        let strict = self.is_strict();
        let joint = admitted.is_bigint_route();
        let bigint_input = matches!(&input, BitzInput::Bigint { .. });
        let placed_layout = self
            .shape
            .bitz_layouts_for(checked.families())
            .filter(|layouts| layouts.is_placed());
        // `prove_strict_bigint_with_keccak` records the stage for live shared ticks.
        let tracked_by_ticks = admitted.has_live_arithmetic()
            && self.has_strict_bigint()
            && matches!(&input, BitzInput::Shared(adapter)
                if adapter.resident_handle().is_none() && adapter.has_shared_ticks());
        let prove = |session: &CudaSession<'_>| {
            let input = if let BitzInput::Shared(adapter) = input {
                if let Some(handle) = adapter.resident_handle() {
                    return session.prove_resident_bitz(checked, handle);
                }
                if adapter.has_shared_ticks() && session.has_strict_bigint() {
                    return adapter.with_shared_keccak(
                        transcript,
                        |transcript, vectors, keccak| {
                            session.prove_strict_bigint_with_keccak(
                                checked,
                                &admitted,
                                transcript,
                                keccak,
                                Some(vectors),
                                wire,
                            )
                        },
                    );
                }
                if adapter.has_shared_ticks() {
                    session.allow_host("keccak.shared")?;
                }
                BitzInput::Shared(adapter)
            } else {
                input
            };
            match session.prove_strict_bigint(checked, &admitted, transcript, None, None, wire)? {
                StrictDispatch::Completed(run) => return Ok(*run),
                StrictDispatch::NotInstalled => {}
            }
            if (strict && (joint || bigint_input)) || placed_layout.is_some() {
                if let Some(layouts) = session.shape.bitz_layouts_for(checked.families()) {
                    return layouts.submit_placed(&session.context, None);
                }
                bitz::check_placement(true, joint || placed_layout.is_some(), bigint_input)?;
            }
            bitz::check_placement(strict, joint, bigint_input)?;
            #[cfg(feature = "cuda")]
            {
                if !session.shape.has_bitz_layouts() && session.shape.auxiliary_slots().is_some() {
                    if joint || bigint_input {
                        bitz::check_placement(true, joint, bigint_input)?;
                    }
                    session.allow_host("bitz.arithmetic")?;
                    return HostBitzWithDeviceAuxiliary(session)
                        .prove_bitz_stream(checked, input, transcript, wire);
                }
                session.prove_integer(checked, &admitted, input, transcript, wire)
            }
            #[cfg(not(feature = "cuda"))]
            {
                if admitted.has_live_arithmetic() {
                    session.allow_host("bitz.arithmetic")?;
                }
                CpuBackend.prove_bitz_stream(checked, input, transcript, wire)
            }
        };
        if tracked_by_ticks {
            prove(self)
        } else if (strict
            && (joint || bigint_input)
            && (admitted.has_live_arithmetic() || !self.has_strict_bigint()))
            || placed_layout.is_some()
        {
            // A direct request without ingress still gets the typed placement error.
            match self.for_proof(checked) {
                Ok(proof) => proof.track(Stage::Bitz, || prove(&proof)),
                Err(err)
                    if matches!(self.source, TraceSource::Replay(_))
                        || self.is_resident_proof() =>
                {
                    Err(err)
                }
                Err(_) => self.track_for(None, Stage::Bitz, || prove(self)),
            }
        } else if admitted.has_live_arithmetic() {
            let proof = self.for_proof(checked)?;
            proof.track(Stage::Bitz, || prove(&proof))
        } else {
            prove(self)
        }
    }

    fn prepare_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        active_cycles: usize,
        family: Option<&FamilyWitness>,
        transcript: &mut T,
    ) -> Result<(), BinaryJoltProverError> {
        self.for_proof(checked)?.prepare_strict_bigint_resident(
            checked,
            proof,
            active_cycles,
            family,
            transcript,
        )
    }

    fn promote_bigint_resident<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        proof: ProofScope,
        family: &FamilyWitness,
    ) -> Result<Option<ResidentBigintSource>, BinaryJoltProverError> {
        self.for_proof(checked)?
            .promote_strict_bigint_resident(checked, proof, family)
    }

    fn release_bigint_resident(&self, proof: ProofScope) {
        self.clear_attached_bigint(Some(proof));
        drop(self.take_resident_replay_bigint(proof));
    }

    fn prove_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        bridge: &dyn ResidentBigintBridge,
        transcript: &mut T,
        vectors: &mut VectorProver,
        #[cfg(not(target_os = "zkvm"))] keccak: Option<&mut dyn SharedKeccakDriver>,
        wire: &mut WireOutput,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        self.for_proof(checked)?.prove_strict_bigint_resident(
            checked,
            bridge,
            transcript,
            vectors,
            #[cfg(not(target_os = "zkvm"))]
            keccak,
            wire,
        )
    }

    fn record_shared_keccak_split<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        vector_draws: usize,
        proof_fields: usize,
    ) -> Result<(), BinaryJoltProverError> {
        self.record_strict_shared_keccak_split(checked, vector_draws, proof_fields)
    }

    fn check_host_bigint_registration<S: BitsCommitmentScheme>(
        &self,
        _checked: &CheckedInputs<'_, S>,
    ) -> Result<(), BinaryJoltProverError> {
        self.allow_host("bigint.register")
    }

    fn register_bigint_resident<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        bridge: &dyn ResidentBigintBridge,
        normalized: &NormalizedLeaves,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
        self.register_strict_bigint_resident(checked, bridge, normalized, transcript, vectors)
    }

    fn bind_placed_outer<S: BitsCommitmentScheme, T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, S>,
        run: IntegerRun,
        transcript: &mut T,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        self.bind_deferred_placed_outer(checked, run, transcript)
    }

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> CudaOracle<S> {
        CudaOracle::Host {
            binding: None,
            state,
            expansion_owner: None,
            record_rows: None,
        }
    }

    fn host_state<S: BitsCommitmentProver>(
        oracle: CudaOracle<S>,
    ) -> Result<S::DispatchState, CudaOracle<S>> {
        match oracle {
            CudaOracle::Host { state, .. } => Ok(state),
            device @ CudaOracle::Device(_) => Err(device),
        }
    }

    fn defer_trace<S: BitsCommitmentProver>(&self, oracle: CudaOracle<S>) -> CudaOracle<S> {
        match oracle {
            CudaOracle::Host {
                binding,
                state,
                expansion_owner,
                record_rows,
            } => CudaOracle::Host {
                binding,
                state: S::defer_trace_codeword(state),
                expansion_owner,
                record_rows,
            },
            device @ CudaOracle::Device(_) => device,
        }
    }

    fn check_configuration(
        &self,
        configuration: Configuration,
    ) -> Result<(), BinaryJoltProverError> {
        if self.shape.is_strict_release() {
            if self.shape.strict_release_configuration() != Some(configuration) {
                return Err(device(CudaError::Capability(
                    CapabilityMiss::Configuration { configuration },
                )));
            }
            return strict_release_configuration_capability(configuration)
                .map_err(|miss| device(CudaError::Capability(miss)));
        }
        if self.shape.has_z3_router_configuration(configuration) {
            return Ok(());
        }
        session_configuration_capability(
            configuration,
            self.shape.memory_layouts().declared_hosted_ports(),
        )
        .map_err(|miss| device(CudaError::Capability(miss)))
    }

    fn check_program(&self, program: &Bytecode) -> Result<(), BinaryJoltProverError> {
        if self.shape.is_strict_release() {
            let configuration = program.configuration();
            if self.shape.strict_release_configuration() != Some(configuration) {
                return Err(device(CudaError::Capability(
                    CapabilityMiss::Configuration { configuration },
                )));
            }
            return strict_release_configuration_capability(configuration)
                .map_err(|miss| device(CudaError::Capability(miss)));
        }
        if self.shape.has_z3_router_program(program) {
            return Ok(());
        }
        session_program_capability(program, self.shape.memory_layouts().declared_hosted_ports())
            .map_err(|miss| device(CudaError::Capability(miss)))
    }

    fn commit_advice<T: PreparedTranscript>(
        &self,
        region: AdviceRegion,
        rows: &Arc<[[u64; ROW_WORDS]]>,
        transcript: &mut T,
    ) -> Result<(WhirCommitment, AdviceCommitmentState), BinaryJoltProverError> {
        self.run_in_session_mode(|| {
            let _observation = Observation::isolate();
            self.oracles
                .unwrap_or(self)
                .commit_session_advice(region, rows, transcript)
        })
    }

    fn reduce_advice<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        self.reduce_advice_for_generation(state, None, request, transcript)
    }

    fn reduce_advice_for_generation<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
    ) -> Result<(AdviceReductionProof, ColumnsClaim), BinaryJoltProverError> {
        self.run_in_session_mode(|| {
            let _observation = Observation::isolate();
            self.oracles.unwrap_or(self).reduce_session_advice(
                state,
                expected_generation,
                request,
                transcript,
            )
        })
    }

    fn reduce_advice_stream<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        self.reduce_advice_stream_for_generation(state, None, request, transcript, wire)
    }

    fn reduce_advice_stream_for_generation<T: PreparedTranscript>(
        &self,
        state: &AdviceCommitmentState,
        expected_generation: Option<u64>,
        request: AdviceReductionRequest<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(F128, ColumnsClaim), BinaryJoltProverError> {
        self.run_in_session_mode(|| {
            let _observation = Observation::isolate();
            self.oracles.unwrap_or(self).reduce_session_advice_stream(
                state,
                expected_generation,
                request,
                transcript,
                wire,
            )
        })
    }

    fn open_advice<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        self.open_advice_for_generation(state, None, opening, transcript)
    }

    fn open_advice_for_generation<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
    ) -> Result<WhirOpeningProof, BinaryJoltProverError> {
        self.oracles.unwrap_or(self).open_session_advice(
            state,
            expected_generation,
            opening,
            transcript,
        )
    }

    fn open_advice_stream<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), BinaryJoltProverError> {
        self.open_advice_stream_for_generation(state, None, opening, transcript, wire)
    }

    fn open_advice_stream_for_generation<T: PreparedTranscript>(
        &self,
        state: AdviceCommitmentState,
        expected_generation: Option<u64>,
        opening: &BitsOpening<'_>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), BinaryJoltProverError> {
        self.oracles.unwrap_or(self).open_session_advice_stream(
            state,
            expected_generation,
            opening,
            transcript,
            wire,
        )
    }

    fn commit_bitz_auxiliary<T: PreparedTranscript>(
        &self,
        source: &AuxSource,
        rows: Arc<[[u64; 4]]>,
        transcript: &mut T,
    ) -> Result<AuxiliaryCommitted, BinaryJoltProverError> {
        self.allow_host("bitz.auxiliary.host_rows")?;
        let auxiliary = self
            .shape
            .auxiliary_slots()
            .ok_or_else(|| device(FoldedWhirError::MissingAuxiliary))?
            .iter()
            .find(|slot| slot.matches_source(source))
            .ok_or_else(|| device(FoldedWhirError::Binding))?;
        let populated = auxiliary
            .reserve(&self.context)
            .and_then(|slot| slot.upload(&rows))
            .map_err(device)?;
        let (commitment, state) =
            CudaAuxiliaryCommitted::commit(source, populated, transcript, None)?;
        self.record_auxiliary_commitment(source, commitment.clone())?;
        Ok(AuxiliaryCommitted::Device {
            commitment,
            rows,
            state: Box::new(state),
        })
    }

    fn open_bitz_auxiliary<T: PreparedTranscript>(
        &self,
        state: BitzAuxiliaryState,
        claim: &ColumnsClaim,
        transcript: &mut T,
    ) -> Result<Vec<u8>, BinaryJoltProverError> {
        self.open_auxiliary_checked(state, |oracle| {
            auxiliary::open_with(transcript, |transcript| {
                oracle.open(&claim.opening(), transcript).map_err(device)
            })
        })
    }

    fn open_bitz_auxiliary_stream<T: PreparedTranscript>(
        &self,
        state: BitzAuxiliaryState,
        claim: &ColumnsClaim,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), BinaryJoltProverError> {
        self.open_auxiliary_checked(state, |oracle| {
            oracle
                .open_stream(&claim.opening(), transcript, wire)
                .map_err(device)
        })
    }

    fn ingress<'a, S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        rows: TraceRows<'a, CudaResidentRows>,
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        self.ingress_compact(checked, rows, None, &[])
    }

    fn ingress_compact<'a, S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        rows: TraceRows<'a, CudaResidentRows>,
        compact: Option<CompactIngressInputs<'_>>,
        rects: &[Rect],
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        self.checked_ingress(checked, || self.stage_ingress_compact(rows, compact, rects))
    }

    fn ingress_and_commit_compact<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        commit: TraceCommit<'_, S>,
        rows: &Arc<[BitsRow]>,
        compact: Option<CompactIngressInputs<'_>>,
        rects: &[Rect],
        reader: Option<CycleReader<'_, D>>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, Self::Oracle<S>), PcsDispatchError> {
        self.ingress_and_commit_compact_stream(
            checked,
            commit,
            CompactCommitInput {
                rows,
                compact,
                rects,
                reader,
            },
            transcript,
            execution,
        )
    }

    fn commit_resident_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: ResidentRowHandle,
        transcript: &mut T,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        let session = self.resident_session_binding();
        let lease = ResidentTraceLease::from_handle_for_session(&self.context, &session, rows)
            .map_err(scheme)?;
        let binding = self.commit_resident_binding(&lease)?;
        let proof = binding.proof;
        let committed = self.track_for(Some(proof), Stage::Commit, || {
            self.measure(1, || {
                self.commit_resident_handle(commit, lease, Arc::clone(&binding), transcript)
            })
        })?;
        #[cfg(feature = "cuda")]
        self.bind_bitz_trace(&committed.1, transcript);
        Ok(committed)
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_, CudaResidentRows>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, CudaOracle<S>), PcsDispatchError> {
        self.commit_trace_with(commit, rows, transcript, execution, None)
    }

    fn open_trace_stream<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        setup: &S::ProverSetup,
        oracle: CudaOracle<S>,
        request: TraceOpeningRequest<'_, '_, S>,
        transcript: &mut T,
        wire: &mut WireOutput,
    ) -> Result<(), PcsDispatchError> {
        let scope = self.oracle_proof_scope(&oracle);
        self.check_strict_bigint_whir_close(oracle.device_shape(), scope)
            .map_err(scheme)?;
        let opened = self.open_tracked(setup, oracle, request, transcript, wire);
        if opened.is_err() {
            self.invalidate_strict_bigint();
            return opened;
        }
        if self.shape.is_strict_release() && self.resident_session_binding().active_generation != 0
        {
            self.verify_strict_release_after_main_open()
                .map_err(scheme)?;
        }
        opened
    }

    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut WireOutput,
    ) -> Result<Output, BinaryJoltProverError> {
        let mut slot = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
        let proof = self.for_proof(checked)?;
        proof.bind_scope(kernels.session().proof_scope())?;
        let early = proof.is_resident_proof()
            || self.is_strict()
                && checked.families().has_integer_records()
                && self.shape.bitz_layouts_for(checked.families()).is_some();
        let mut expanded = if early {
            slot.take_if(|trace| trace.belongs_to_proof(kernels.session().proof_scope()))
        } else {
            drop(slot.take());
            let native = witness.bits().ok();
            let staged = native.and_then(|native| self.rows_for_expansion(native));
            proof.track(Stage::Expand, || {
                let expanded = self.measure(4, || match (native, staged) {
                    (Some(native), Some(staged)) => proof.expand_trace(
                        kernels,
                        witness,
                        native,
                        staged,
                        Some(checked.families()),
                    ),
                    _ => Ok(None),
                })?;
                if expanded.is_none() {
                    self.allow_host("trace.expand")?;
                }
                Ok::<_, BinaryJoltProverError>(expanded)
            })?
        };
        let proved = proof.track(Stage::Outer, || {
            self.measure(3, || {
                if early && expanded.is_none() {
                    self.allow_host("trace.expand")?;
                }
                proof.prove_outer(
                    checked,
                    kernels,
                    witness,
                    transcript,
                    vectors,
                    expanded.as_ref(),
                    wire,
                )
            })
        })?;
        if let Some(trace) = expanded.as_mut() {
            trace.integer_records = None;
            if !early {
                self.record(4);
            }
        }
        *slot = expanded;
        Ok(proved)
    }

    fn router_slots_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        outer: &Output,
        out: &mut WireOutput,
    ) -> Result<RouterSlotsBatchOutput, BinaryJoltProverError> {
        let proof = self.for_proof(checked)?;
        proof.track(Stage::Slots, || {
            let scope = kernels.session().proof_scope();
            proof.bind_scope(scope)?;
            let result =
                proof.prove_router_slots(checked, kernels, witness, transcript, outer, out);
            drop(proof.take_resident_slots_prefix(scope));
            result.inspect_err(|_| proof.clear_attached_bigint(Some(scope)))
        })
    }

    fn router_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: LinkWitness<'_>,
        transcript: (&mut T, &mut VectorProver, &mut WireOutput),
        outer: &Output,
        slots: &RouterSlotsBatchOutput,
    ) -> Result<(RouterCycleValues, RouterCyclesBatchOutput), BinaryJoltProverError> {
        let proof = self.for_proof(checked)?;
        let proved = proof.track(Stage::Cycles, || {
            let scope = kernels.session().proof_scope();
            proof.bind_scope(scope)?;
            let result =
                proof.prove_router_cycles(checked, kernels, witness, transcript, outer, slots);
            drop(proof.take_resident_cycles(scope));
            result.inspect_err(|_| proof.clear_attached_bigint(Some(scope)))
        });
        proof.release_crossing_maps();
        proved
    }

    fn memory_read_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut WireOutput),
        inputs: MemoryReadInputs<'_>,
    ) -> Result<MemoryReadBatchOutput, BinaryJoltProverError> {
        self.for_proof(checked)?.prove_memory_read(
            checked,
            kernels,
            (transcript, vectors, wire),
            inputs,
        )
    }

    fn memory_image_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        channels: (&mut T, &mut WireOutput),
        slots: &RouterSlotsBatchOutput,
        read: &MemoryReadBatchOutput,
    ) -> Result<MemoryImageBatchOutput, BinaryJoltProverError> {
        self.for_proof(checked)?
            .prove_memory_image(checked, kernels, witness, channels, slots, read)
    }

    fn memory_value_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryValueInputs<'_>,
    ) -> Result<MemoryValueBatchOutput, BinaryJoltProverError> {
        self.for_proof(checked)?
            .prove_memory_value(checked, kernels, channels, inputs)
    }

    fn memory_bytecode_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut WireOutput),
        inputs: MemoryBytecodeInputs<'_>,
        host: impl FnOnce(
            &mut T,
            &mut CpuKernels<'_, D>,
            &mut WireOutput,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<MemoryBytecodeBatchOutput, BinaryJoltProverError> {
        self.for_proof(checked)?
            .prove_memory_bytecode(checked, kernels, channels, inputs, host)
    }

    fn reduce_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        transcript: (&mut T, &mut WireOutput),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BitsColumns, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        let proof = self.for_proof(checked)?;
        let result = proof.track(Stage::Reduce, || {
            proof.bind_scope(kernels.session().proof_scope())?;
            let _slab = proof
                .placed_for_reduction(kernels.session().proof_scope())
                .map_err(device)?;
            proof.prove_reduce_cycles(checked, kernels, transcript, inputs, families, host)
        });
        #[cfg(feature = "cuda")]
        if let Some(gate) = self
            .reduce_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            if result.is_ok() && self.context.record_after_reduce().is_ok() {
                gate.signal_ready();
            } else {
                gate.cancel();
            }
        }
        if result.is_err() {
            self.invalidate_strict_bigint();
        }
        result
    }

    fn reduce_columns<T: PreparedTranscript>(
        &self,
        member: &FamilyMember,
        point: &[F128],
        columns: &[F128],
        coefficient: F128,
        residual: F128,
        transcript: (&mut T, &mut WireOutput),
    ) -> Result<Option<ColumnsClaim>, BinaryJoltProverError> {
        self.prove_reduce_columns(member, point, columns, coefficient, residual, transcript)
    }
}

impl CudaSession<'_> {
    pub(super) fn checked_ingress<'a, S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        stage: impl FnOnce() -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError>,
    ) -> Result<TraceRows<'a, CudaResidentRows>, BinaryJoltProverError> {
        if matches!(self.source, TraceSource::Replay(_)) {
            return Err(device(PreparationError::ForeignTicket));
        }
        let digest = *checked.preprocessing().program().binding_digest();
        self.track_ingress(checked, || {
            let chains = checked
                .chains()
                .map_err(BinaryJoltVerifierError::ProofShape)?;
            let hosted_ports = self
                .shape
                .memory_layouts_for(checked.families())
                .check_hosted_port_capability(checked)
                .inspect_err(|_| telemetry::decline("ingress.capability", true))
                .map_err(device)?;
            let z3_authorized = !chains.has_shared_ticks()
                && self
                    .shape
                    .router_layouts_for(checked.families())
                    .covers_z3_routers(checked);
            if !self.shape.is_strict_release() && !z3_authorized {
                session_ingress_capability(checked, chains, hosted_ports)
                    .inspect_err(|_| telemetry::decline("ingress.capability", true))
                    .map_err(device)?;
            }
            if self.is_strict() && self.shape.outer_products_for(checked.families()).is_none() {
                virtual_operand_capability(checked.families())
                    .inspect_err(|_| telemetry::decline("ingress.capability", true))
                    .map_err(device)?;
            }
            self.shape
                .check_binding(checked)
                .inspect_err(|_| telemetry::decline("ingress.binding", true))
                .map_err(device)?;
            let configuration = checked.layout().configuration();
            if configuration.zbc()
                && !self
                    .shape
                    .router_layouts_for(checked.families())
                    .covers_binary(checked.layout(), !checked.families().binary().is_empty())
            {
                telemetry::decline("ingress.capability", true);
                return Err(device(CapabilityMiss::Configuration { configuration }));
            }
            if self
                .proofs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .program
                .is_some_and(|prior| prior != digest)
            {
                telemetry::decline("ingress.program", true);
                return Err(device(CapabilityMiss::Continuation));
            }
            if self.shape.requires_device() {
                self.bind_whir_program(checked)?;
            }
            if self.shape.is_strict_release() {
                let _ = self.begin_strict_release_cut(checked.families().clone())?;
            }
            let _span = tracing::info_span!("cuda.ingress").entered();
            self.release_retired_front();
            self.measure(0, stage)
        })
    }

    fn open_auxiliary_checked<R>(
        &self,
        state: BitzAuxiliaryState,
        open: impl FnOnce(FoldedAuxiliaryOracle) -> Result<R, BinaryJoltProverError>,
    ) -> Result<R, BinaryJoltProverError> {
        let CudaAuxiliaryCommitted { source, oracle } =
            *state.downcast::<CudaAuxiliaryCommitted>().map_err(|_| {
                self.invalidate_strict_bigint();
                device(FoldedWhirError::Binding)
            })?;
        self.check_strict_bigint_auxiliary_open(&source)
            .map_err(device)?;
        if !self.context.same_context(&oracle.rows().ctx) {
            self.invalidate_strict_bigint();
            return Err(device(FoldedWhirError::Binding));
        }
        let opened = open(oracle);
        if opened.is_err() {
            let generation = self.resident_session_binding().active_generation;
            if generation != 0 {
                self.poison_resident_generation(generation);
            }
            self.invalidate_strict_bigint();
            return opened;
        }
        self.record_strict_bigint_auxiliary_open(&source)
            .map_err(device)?;
        self.note_whir_aux_open_completion();
        if self.shape.is_strict_release() && self.resident_session_binding().active_generation != 0
        {
            let _ = self.verify_strict_release_completions().map_err(device)?;
        }
        opened
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, panic_any, AssertUnwindSafe};
    use std::sync::{Arc, Mutex};
    use std::thread::scope;

    use binary_jolt_prover::prover::{WarmFaultScope, WarmRequestFault};

    use super::{join_overlap_prebuild, OverlapPrebuildGuard};

    // keep: (b) scoped overlap panic latches warm fault while cold matches ordinary join disposal.
    #[test]
    #[expect(clippy::panic, reason = "simulates a panicked scoped prebuild worker")]
    fn overlap_prebuild_panic_latches_warm_fault() {
        let cold = scope(|threads| {
            let handle = threads.spawn(|| panic!("simulated overlap panic"));
            join_overlap_prebuild(handle, false)
        });
        assert_eq!(cold, Ok(()));

        struct DropPanic;
        impl Drop for DropPanic {
            fn drop(&mut self) {
                panic!("simulated payload drop panic");
            }
        }
        let cold_drop_panic = catch_unwind(AssertUnwindSafe(|| {
            let _ = scope(|threads| {
                let handle = threads.spawn(|| panic_any(DropPanic));
                join_overlap_prebuild(handle, false)
            });
        }));
        assert!(cold_drop_panic.is_err());

        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter(Arc::clone(&fault));
        let warm: Result<Option<u8>, _> = scope(|threads| {
            let handle = threads.spawn(|| panic!("simulated overlap panic"));
            let ready = Arc::new(Mutex::new(None));
            let mut guard = OverlapPrebuildGuard::new(true);
            guard.set(Some((handle, ready)));
            guard.finish()
        });
        assert!(warm.is_err());
        assert!(fault.is_faulted());
    }
}
