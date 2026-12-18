#[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
use binary_jolt_prover::prover::latch_warm_teardown;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{capacity::CapacityProfile, handoff, OverlappedStream, StreamChunk},
    prover::ProvingBackend,
};
use binary_jolt_tracer::segment::{RecordDomains, Scout};
use binary_jolt_verifier::join::{compose, FlatDecoded, NoObserver};
#[cfg(test)]
use binary_jolt_verifier::snapshot::SnapshotCertificate;
use binary_jolt_verifier::{
    admission::Admission,
    advice::{AdvicePolicy, CheckedAdvisedExecution},
    continuation::{Continuation, Role},
    join::ExecutionStatement,
    proof::inspect,
};
use serde_json::Value;
use std::{collections::VecDeque, error::Error, time::Instant};

use crate::{guest::AcceptedChunk, PipelineResult};

use super::{
    genesis_statement,
    markers::{
        instant_range_ns, monotonic_ns, ChunkIntervals, RunnerMarkerLedger, RunnerMarkerSession,
    },
    BlockChunkTiming, BlockProgram, BlockSource, ChunkCut, ChunkPublication, CutPlanner,
    CutRefusal, PreparedBlock, PreparedChunk, PreparedProgram, ProgramRequest, RamPlan,
    StreamEvent, StreamPurpose, StreamResult,
};

type MarkerSink<'m> = &'m mut dyn FnMut(Value) -> Result<(), String>;

pub(super) struct MarkerOutput<'a, 'm> {
    pub(super) run: &'a str,
    pub(super) workload: &'a str,
    pub(super) route: &'a str,
    pub(super) sink: MarkerSink<'m>,
}

struct ActiveMarkers<'m> {
    ledger: RunnerMarkerLedger,
    sink: MarkerSink<'m>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum TestFault {
    None,
    CorruptOriginalProof { chunk: usize },
    CorruptProofWire { chunk: usize },
    CorruptRedecodedProof { chunk: usize },
    CorruptCertificateWire { chunk: usize },
    CorruptDecodedSeam { seam: usize },
    CorruptJoinInput { chunk: usize },
}

#[expect(
    clippy::too_many_arguments,
    reason = "the shared stream driver keeps request, optional pre-admitted program, callbacks, and markers explicit"
)]
pub(super) fn prove_inner<'m>(
    request: ProgramRequest<'_>,
    prepared: Option<PreparedBlock<'_>>,
    admission: &Admission,
    (proving, planner): (&impl ProvingBackend, &impl CutPlanner),
    purpose: StreamPurpose<'_>,
    start: impl FnOnce(&BlockSource<'_>, RecordDomains, &[(u64, u64)]) -> StreamResult<Scout> + Send,
    mut publish: impl FnMut(StreamEvent<'_>) -> PipelineResult<()>,
    markers: Option<MarkerOutput<'_, 'm>>,
    #[cfg(test)] fault: TestFault,
) -> StreamResult<()> {
    let setup =
        tracing::info_span!("continuation.block.setup", start_ns = monotonic_ns()).entered();
    let ProgramRequest {
        program,
        public_input,
        advice,
        chunk_cap,
        expected_output,
        memory,
        configuration,
        log_T,
        ram,
        replay_cuts,
    } = request;
    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    let prestarted;
    let (mut owned_program, borrowed_program, plans, request_program, warm_request) =
        if let Some(prepared) = prepared {
            #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
            {
                prestarted = prepared.prestarted;
            }
            let plans = prepared.plans;
            match prepared.admitted {
                PreparedProgram::Owned(admitted) => (
                    Some((*admitted).into_matched(&program, memory, configuration, admission)?),
                    None,
                    plans,
                    Some(program),
                    false,
                ),
                PreparedProgram::Borrowed(admitted) => {
                    admitted.check_match(&program, memory, configuration, admission)?;
                    (None, Some(&admitted.program), plans, Some(program), false)
                }
                #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
                PreparedProgram::Bound(admitted) => {
                    admitted.check_config_match(memory, configuration, admission)?;
                    (None, Some(&admitted.program), plans, None, true)
                }
            }
        } else {
            #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
            {
                prestarted = None;
            }
            (
                Some(BlockProgram::admit(
                    program,
                    memory,
                    configuration,
                    admission,
                )?),
                None,
                None,
                None,
                false,
            )
        };
    let (mut owned_source, owned_statics, memory) = if let Some(owned) = owned_program.take() {
        let BlockProgram {
            source,
            preprocessing,
            memory,
            protected,
        } = owned;
        (Some((source, protected)), Some(preprocessing), memory)
    } else {
        let borrowed = borrowed_program.ok_or("missing block program")?;
        (None, None, borrowed.memory)
    };
    let genesis = genesis_statement(&memory, public_input, expected_output)?;
    if let Some((layout, _)) = replay_cuts {
        if *layout != genesis.device.memory_layout {
            return Err(CutRefusal {
                index: 0,
                check: "memory layout".into(),
            }
            .into());
        }
    }
    let preprocessing = match (&owned_statics, borrowed_program) {
        (Some(statics), _) => statics,
        (None, Some(borrowed)) => &borrowed.preprocessing,
        (None, None) => return Err("missing block preprocessing".into()),
    };
    let genesis = &genesis;
    let (ram, fixed) = match (&purpose, replay_cuts) {
        (StreamPurpose::Profiled(_), Some((_, cuts))) => {
            (RamPlan::Automatic, Some(ram.fixed_cuts(cuts)?))
        }
        _ => (ram, None),
    };
    let parameters = preprocessing.registered_parameters()?;
    let builder = ram.builder(preprocessing, genesis, log_T, &parameters)?;
    let backend = BinaryJoltBackend::optimized();
    let verifier = preprocessing.verifier();
    let key = verifier.key().ok_or("missing committed key")?.to_bytes();
    let mut marker_state = markers.map(|m| {
        let session = RunnerMarkerSession::new(m.run, m.workload, m.route, verifier.hash_suite());
        ActiveMarkers {
            ledger: RunnerMarkerLedger::new(session),
            sink: m.sink,
        }
    });
    let release_immediately = matches!(purpose, StreamPurpose::Flat(None));
    let mut chunks = Vec::new();
    let mut proofs = Vec::new();
    let mut certificates = Vec::new();
    let mut failure_stage: &'static str = "continuation.block.stream";
    let mut failure_cut: u32 = 0;
    let mut publish_proof = |ready: StreamChunk,
                             (cut, declared): (ChunkCut, Option<CapacityProfile>),
                             common: &CheckedAdvisedExecution,
                             failure_stage: &mut &'static str,
                             failure_cut: &mut u32,
                             marker_state: &mut Option<ActiveMarkers<'m>>|
     -> StreamResult<()> {
        let StreamChunk {
            proven: mut output,
            index,
            seal: prove,
            seal_interval,
            certificate_wait,
            certificate_wait_interval,
        } = ready;
        if index != chunks.len() {
            *failure_stage = "continuation.block.publish";
            *failure_cut = u32::try_from(index).unwrap_or(u32::MAX);
            return Err("out-of-order chunk publication".into());
        }
        let cut_u32 = u32::try_from(index).unwrap_or(u32::MAX);
        *failure_cut = cut_u32;
        let _span = tracing::info_span!("continuation.block.publish", chunk = index).entered();
        let role = output
            .chunk
            .statement
            .continuation
            .as_ref()
            .map_or(Role::Single, Continuation::role);

        #[cfg(test)]
        if matches!(fault, TestFault::CorruptOriginalProof { chunk } if chunk == index) {
            output.chunk.proof.truncate(1);
        }

        *failure_stage = "continuation.block.publish.proof_wire";
        let pw_start = Instant::now();
        let (cut, log_K_ram, trace_log, records) =
            tracing::info_span!("continuation.block.publish.proof_wire", chunk = index).in_scope(
                || -> StreamResult<_> {
                    #[cfg(test)]
                    if matches!(fault, TestFault::CorruptProofWire { chunk } if chunk == index) {
                        *output.chunk.proof.first_mut().ok_or("empty proof wire")? ^= 0xff;
                    }
                    let header = inspect(&output.chunk.proof, verifier, &output.chunk.statement)?;
                    let log_K_ram = header.log_K_ram();
                    let trace_log = header.log_T().get();
                    let records = header.into_records();
                    if let Some(profile) = declared {
                        if !profile
                            .iter()
                            .eq(records.iter().map(|entry| (entry.ty(), entry.capacity())))
                        {
                            return Err(CutRefusal {
                                index,
                                check: "declared record capacities".into(),
                            }
                            .into());
                        }
                    }
                    if log_K_ram != cut.log_ram || trace_log != log_T {
                        return Err("chunk proof dimensions differ from its planned cut".into());
                    }
                    #[cfg(feature = "test-utils")]
                    let cut = {
                        let mut cut = cut;
                        for entry in &records {
                            if let Some(count) = entry.count() {
                                cut.counts[usize::from(entry.ty().id())] = count;
                            }
                        }
                        if let Some((_, expected)) = replay_cuts {
                            cut.check_counts(index, expected)?;
                        }
                        cut
                    };
                    Ok((cut, log_K_ram, trace_log, records))
                },
            )?;
        let pw_end = Instant::now();
        let wire = pw_end.saturating_duration_since(pw_start);

        #[cfg(test)]
        if matches!(fault, TestFault::CorruptRedecodedProof { chunk } if chunk == index) {
            *output.chunk.proof.last_mut().ok_or("empty proof body")? ^= 1;
        }

        *failure_stage = "continuation.block.publish.verify";
        let verify_start = Instant::now();
        let receipt = tracing::info_span!("continuation.block.publish.verify", chunk = index)
            .in_scope(|| output.verify_receipt(verifier, Some(common)))?;
        let verify_end = Instant::now();
        let verify = verify_end.saturating_duration_since(verify_start);

        *failure_stage = "continuation.block.publish.certificate_wire";
        let (certificate, certificate_wire, cert_wire_ns, cert_wire_bytes) =
            if output.certificate.is_some() {
                let cw_start = Instant::now();
                let cert = tracing::info_span!(
                "continuation.block.publish.certificate_wire",
                chunk = index
            )
            .in_scope(|| -> StreamResult<_> {
                #[cfg(test)]
                if matches!(fault, TestFault::CorruptCertificateWire { chunk } if chunk == index) {
                    let mut wire = output
                        .take_certificate_wire()?
                        .ok_or("missing seam certificate")?;
                    let _ = wire.bytes.pop().ok_or("empty certificate wire")?;
                    let n = output
                        .chunk
                        .statement
                        .continuation
                        .as_ref()
                        .and_then(Continuation::snapshot_in)
                        .ok_or("missing incoming snapshot")?
                        .n();
                    let _ = SnapshotCertificate::from_bytes(n, &wire.bytes)?;
                    return Ok(Some(wire));
                }
                Ok(output.take_certificate_wire()?)
            })?;
                let cw_end = Instant::now();
                let elapsed = cw_end.saturating_duration_since(cw_start);
                match cert {
                    Some(certificate) => {
                        let bytes_len = certificate.bytes.len() as u64;
                        certificates.push(certificate.decoded);
                        (
                            Some(certificate.bytes),
                            Some(elapsed),
                            Some(instant_range_ns(&(cw_start..cw_end))),
                            bytes_len,
                        )
                    }
                    None => (None, None, None, 0),
                }
            } else {
                (None, None, None, 0)
            };

        let last = output
            .chunk
            .statement
            .continuation
            .as_ref()
            .is_none_or(|continuation: &Continuation| !continuation.has_output());
        let timing = BlockChunkTiming {
            index,
            last,
            prove,
            wire,
            verify,
            certificate_wire,
            certificate_wait,
        };
        let proof_wire_bytes = output.chunk.proof.len() as u64;
        proofs.push(output.chunk);
        chunks.push(AcceptedChunk {
            cut,
            log_T: trace_log,
            records,
            prove_seconds: prove.as_secs_f64(),
            verify_seconds: verify.as_secs_f64(),
            log_K_ram,
            receipt: Some(Box::new(receipt)),
            certificate,
        });
        *failure_stage = "continuation.block.publish.callback";
        publish(StreamEvent::Chunk(ChunkPublication {
            configuration,
            key: &key,
            genesis,
            advice: common,
            chunks: &mut chunks,
            proofs: &proofs,
            last,
            cpu_prove_seconds: Some(prove.as_secs_f64()),
            timing,
        }))
        .map_err(|error| -> Box<dyn Error + Send + Sync> {
            match error.downcast::<CutRefusal>() {
                Ok(refusal) => refusal,
                Err(error) => error.to_string().into(),
            }
        })?;
        if release_immediately {
            if let Some(chunk) = chunks.get_mut(index) {
                chunk.receipt = None;
                chunk.certificate = None;
            }
        }
        if let Some(active) = marker_state.as_mut() {
            active
                .ledger
                .record_chunk(
                    ChunkIntervals {
                        index: cut_u32,
                        role,
                        seal_ns: instant_range_ns(&seal_interval),
                        certificate_wait_ns: certificate_wait_interval
                            .as_ref()
                            .map(instant_range_ns),
                        proof_wire_ns: instant_range_ns(&(pw_start..pw_end)),
                        proof_wire_bytes,
                        verify_ns: instant_range_ns(&(verify_start..verify_end)),
                        certificate_wire_ns: cert_wire_ns,
                        certificate_wire_bytes: cert_wire_bytes,
                    },
                    active.sink,
                )
                .map_err(|error| -> Box<dyn Error + Send + Sync> { error.into() })?;
        }
        Ok(())
    };
    #[cfg(feature = "test-utils")]
    let count_flags = !matches!(purpose, StreamPurpose::Flat(_)) || replay_cuts.is_some();
    let mut dropper = None;
    let proved = (|| -> StreamResult<()> {
        let (source, protected) = match (&owned_source, borrowed_program) {
            (Some((source, protected)), _) => (source, protected),
            (None, Some(borrowed)) => (&borrowed.source, &borrowed.protected),
            (None, None) => return Err("missing block source".into()),
        };
        let trace = BlockSource {
            genesis,
            source,
            preprocessing,
            memory,
            protected,
            advice,
        };
        let builder = builder.with_untrusted_advice_with_backend(advice, chunk_cap, proving)?;
        let builder = if let StreamPurpose::Profiled(profile) = purpose {
            let builder = match &fixed {
                Some(cuts) => builder.with_fixed_cuts(cuts)?,
                None => builder,
            };
            let builder = builder.with_run_profile(profile.run.clone(), profile.declaration)?;
            #[cfg(feature = "test-utils")]
            let builder = builder.with_trial_rule(profile.trial)?;
            builder
        } else {
            builder
        };
        let prover = builder.into_prover_with_backend(&backend, proving)?;
        let (builder, mut sealer) = prover.into_overlapped_parts();
        if proving.continuation_snapshots().is_some() {
            dropper = Some(if warm_request {
                sealer.spawn_warm_dropper()?
            } else {
                sealer.spawn_dropper()?
            });
        }
        let mut stream = if warm_request {
            OverlappedStream::new_warm()?
        } else {
            OverlappedStream::new()?
        };
        // A push can release the previous cut while retaining the current one.
        let mut planned = VecDeque::with_capacity(2);
        #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
        struct DriverTeardownWatchdog {
            completed_ok: bool,
        }
        #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
        impl Drop for DriverTeardownWatchdog {
            fn drop(&mut self) {
                if !self.completed_ok {
                    latch_warm_teardown(true);
                }
            }
        }
        #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
        let mut driver_watchdog = if warm_request {
            Some(DriverTeardownWatchdog {
                completed_ok: false,
            })
        } else {
            None
        };
        drop(setup);
        let mut consume = |(witness, cut, declared, plan): PreparedChunk<_>| -> StreamResult<()> {
            #[cfg(feature = "test-utils")]
            let cut = {
                let mut cut = cut;
                if count_flags {
                    cut.count_flags(witness.witness())?;
                }
                cut
            };
            let index = witness
                .statement()
                .continuation
                .as_ref()
                .map_or(0, Continuation::index);
            planned.push_back((cut, declared));
            failure_stage = "continuation.seal";
            failure_cut = index;
            let ready = planner.push(plan, preprocessing, &mut stream, &mut sealer, witness)?;
            if let Some(ready) = ready {
                let common = sealer
                    .advised_execution()
                    .ok_or("missing advised execution")?;
                publish_proof(
                    ready,
                    planned.pop_front().ok_or("missing planned cut")?,
                    common,
                    &mut failure_stage,
                    &mut failure_cut,
                    &mut marker_state,
                )?;
            }
            failure_stage = "continuation.block.stream";
            failure_cut = index.saturating_add(1);
            Ok(())
        };
        let expected = replay_cuts.map(|(_, cuts)| cuts);
        let plans = (plans, planner);
        // Host sealing and expansion share Rayon and each needs a full witness slab.
        // Keep only the compact scout plan ahead. Resident snapshots can overlap both.
        let run = if proving.continuation_snapshots().is_none() {
            trace.assemble(
                builder,
                start,
                plans,
                #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
                prestarted,
                purpose,
                expected,
                &mut consume,
            )
        } else if warm_request {
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            handoff::run_warm(
                move |publish| {
                    tracing::dispatcher::with_default(&dispatch, || {
                        trace.assemble(
                            builder,
                            start,
                            plans,
                            #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
                            prestarted,
                            purpose,
                            expected,
                            publish,
                        )
                    })
                },
                consume,
            )
        } else {
            let dispatch = tracing::dispatcher::get_default(Clone::clone);
            handoff::run(
                move |publish| {
                    tracing::dispatcher::with_default(&dispatch, || {
                        trace.assemble(
                            builder,
                            start,
                            plans,
                            #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
                            prestarted,
                            purpose,
                            expected,
                            publish,
                        )
                    })
                },
                consume,
            )
        };
        if let Err(error) = run {
            #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
            if warm_request {
                latch_warm_teardown(true);
            }
            stream.cancel(&mut sealer);
            return Err(error);
        }
        failure_stage = "continuation.certificate.drain";
        failure_cut = failure_cut.saturating_sub(1);
        if let Some(last) = stream.drain(&mut sealer)? {
            let common = sealer
                .advised_execution()
                .ok_or("missing advised execution")?;
            if let Err(error) = publish_proof(
                last,
                planned.pop_front().ok_or("missing final cut")?,
                common,
                &mut failure_stage,
                &mut failure_cut,
                &mut marker_state,
            ) {
                #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
                if warm_request {
                    latch_warm_teardown(true);
                }
                stream.cancel(&mut sealer);
                return Err(error);
            }
        }
        if !planned.is_empty() {
            return Err("unpublished planned cut".into());
        }
        #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
        {
            if let Some(watchdog) = driver_watchdog.as_mut() {
                watchdog.completed_ok = true;
            }
            if warm_request {
                latch_warm_teardown(false);
            }
        }
        tracing::info_span!("continuation.block.teardown", part = "stream")
            .in_scope(|| drop((planned, stream, sealer)));
        Ok(())
    })();
    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    if warm_request && proved.is_err() {
        latch_warm_teardown(true);
    }
    tracing::info_span!("continuation.block.teardown", part = "source")
        .in_scope(|| drop(owned_source.take()));
    if let Err(error) = proved.map_err(CutRefusal::from_boundary) {
        if let Some(active) = marker_state.as_mut() {
            active.ledger.record_failure(
                failure_stage,
                failure_cut,
                &error.to_string(),
                active.sink,
            );
        }
        return Err(error);
    }
    let release = tracing::info_span!("continuation.block.release").entered();
    drop(chunks);
    if let Err(error) = publish(StreamEvent::Released).map_err(|error| error.to_string()) {
        #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
        if warm_request {
            latch_warm_teardown(true);
        }
        if let Some(active) = marker_state.as_mut() {
            active.ledger.record_failure(
                "continuation.block.release",
                u32::try_from(proofs.len()).unwrap_or(u32::MAX),
                &error,
                active.sink,
            );
        }
        return Err(error.into());
    }
    if let Some(active) = marker_state.as_mut() {
        active.ledger.mark_released();
    }

    #[cfg(test)]
    match fault {
        TestFault::CorruptDecodedSeam { seam } => {
            let certificate = certificates.get_mut(seam).ok_or("missing certificate")?;
            *certificate.opening.first_mut().ok_or("empty certificate")? ^= 1;
        }
        TestFault::CorruptJoinInput { chunk } => {
            let target = proofs.get_mut(chunk).ok_or("missing proof")?;
            *target.proof.last_mut().ok_or("empty proof body")? ^= 1;
        }
        _ => {}
    }

    let execution = ExecutionStatement {
        statement: genesis.clone(),
        n_max: chunk_cap,
    };
    drop(release);
    let join_start = Instant::now();
    let joined = tracing::info_span!("continuation.block.join").in_scope(|| {
        compose(
            FlatDecoded {
                preprocessing: verifier,
                execution: &execution,
                chunks: &proofs,
                certificates: &certificates,
                policy: AdvicePolicy::Require,
                expected_halt_pc: None,
            },
            NoObserver,
        )
    });
    let join_end = Instant::now();
    if let Err(error) = joined {
        #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
        if warm_request {
            latch_warm_teardown(true);
        }
        if let Some(active) = marker_state.as_mut() {
            active.ledger.record_failure(
                "continuation.block.join",
                u32::try_from(proofs.len()).unwrap_or(u32::MAX),
                &error.to_string(),
                active.sink,
            );
        }
        return Err(error.into());
    }
    if let Some(active) = marker_state.as_mut() {
        tracing::info_span!("continuation.block.markers")
            .in_scope(|| {
                active
                    .ledger
                    .record_join_and_summary(instant_range_ns(&(join_start..join_end)), active.sink)
            })
            .map_err(|error| -> Box<dyn Error + Send + Sync> { error.into() })?;
    }
    #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
    if warm_request {
        latch_warm_teardown(false);
    }
    tracing::info_span!("continuation.block.teardown", part = "preprocessing")
        .in_scope(|| drop((certificates, proofs, owned_statics)));
    tracing::info_span!("continuation.block.teardown", part = "request")
        .in_scope(|| drop((execution, marker_state, key, backend, request_program)));
    tracing::info_span!("continuation.block.teardown", part = "witness_drop")
        .in_scope(|| drop(dropper));
    Ok(())
}
