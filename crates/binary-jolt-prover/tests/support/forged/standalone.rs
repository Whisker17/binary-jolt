use super::{adjust_linear, emit_forged_memory_bytecode, DishonestRounds};
use binary_jolt_arith::column::CONTROL_RESIDUAL;
use binary_jolt_arith::decode::CrossingControl;
use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_arith::BitsRow;
use binary_jolt_kernels::column_pass::ColumnPassPlan;
use binary_jolt_kernels::outer::lane_rows::{LaneSplit, OuterLaneRowsCore};
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::memory::RegistersReadCheckingPrepare;
use binary_jolt_prover::optimized::ram::RamReadCheckingPrepare;
use binary_jolt_prover::optimized::ram_output::RamOutputCheckPrepare;
use binary_jolt_prover::plane::{
    BinaryJoltPlane, BinaryJoltWitness, DigitWord, InitialRam, TraceRef, WitnessTraceRef,
};
use binary_jolt_prover::prover::backend::{
    CpuKernels, LinkWitness, MemoryBytecodeInputs, MemoryReadInputs, MemoryValueInputs,
    ProvingBackend,
};
use binary_jolt_prover::prover::{CpuBackend, ProverPreprocessing};
use binary_jolt_prover::recorder::StreamRecorder;
use binary_jolt_prover::stages::{memory, spartan};
use binary_jolt_prover::state::{BinaryProofState, WithState};
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::advice::CheckedAdvisedExecution;
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::bitz::placement::commit_preamble;
use binary_jolt_verifier::commitment::{BitsGeometry, BitsWire};
use binary_jolt_verifier::continuation;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::program::ProgramShape;
use binary_jolt_verifier::proof::write_header;
use binary_jolt_verifier::public::routes::RouteTensors;
use binary_jolt_verifier::snapshot::SnapshotIdentity;
use binary_jolt_verifier::stages::memory::read::MemoryReadBatchOutputClaims;
use binary_jolt_verifier::stages::memory::value::verify::AdvisedRam;
use binary_jolt_verifier::stages::spartan::lane::{
    verify as spartan_lane_verify, SpartanLaneBatchInputClaims, SpartanOuterOutputClaims,
};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use jolt_field::{One, Zero, F128};
use jolt_kernels::{KernelContext, PrepareKernelWithPlane, ProverInputs};
use jolt_sumcheck::{prove_batch, ProveRounds, SequentialRounds, SumcheckRecorder};
use jolt_verifier::VerifierError;
use std::sync::Arc;

fn is_wire_truncated(error: &BinaryJoltVerifierError) -> bool {
    match error {
        BinaryJoltVerifierError::Wire {
            error: ProofDecodeError::Truncated,
            ..
        } => true,
        BinaryJoltVerifierError::Batch { source, .. } => is_wire_truncated(source),
        _ => false,
    }
}

/// Asserts that `error` is a semantic rejection at `expected_batch`, never wire truncation.
pub fn assert_semantic_batch_rejection(
    error: &BinaryJoltVerifierError,
    expected_batch: &str,
    case: &str,
) {
    let semantic = matches!(
        error,
        BinaryJoltVerifierError::Batch { batch, source }
            if *batch == expected_batch
                && (matches!(
                    source.as_ref(),
                    BinaryJoltVerifierError::TerminalMismatch { batch } if *batch == expected_batch
                ) || matches!(
                    source.as_ref(),
                    BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed { stage, .. })
                        if stage == expected_batch
                ) || matches!(
                    source.as_ref(),
                    BinaryJoltVerifierError::FinalPcNotHalt { .. } if expected_batch == "memory.bytecode"
                ))
    );
    assert!(
        semantic,
        "{case}: expected semantic rejection at {expected_batch}, got {error:?}"
    );
}

/// Asserts that an honest proof prefix stopped after `passed_batch` passes `passed_batch`
/// and fails only on wire truncation at a later stage.
pub fn assert_honest_prefix_passes_batch(
    error: &BinaryJoltVerifierError,
    passed_batch: &str,
    case: &str,
) {
    assert!(
        is_wire_truncated(error)
            && !matches!(error, BinaryJoltVerifierError::Batch { batch, .. } if *batch == passed_batch),
        "{case}: expected honest prefix to pass {passed_batch} and fail later on truncation, got {error:?}"
    );
}

fn snapshot_columns(
    snapshot: SnapshotIdentity,
    words: InitialRam<'_>,
    address: &[F128],
) -> Box<[F128; 256]> {
    let row = &address[2..usize::from(snapshot.n())];
    let geometry = snapshot.geometry().unwrap();
    let plan = ColumnPassPlan::new(1 << geometry.log_rows, row).unwrap();
    let mut result = Box::new([F128::zero(); 256]);
    for &(index, mut word) in words {
        if word == 0 {
            continue;
        }
        let row_index = usize::try_from(index >> 2).unwrap();
        let weight =
            plan.low()[row_index % plan.low().len()] * plan.high()[row_index / plan.low().len()];
        let start = ((index & 3) * 64) as usize;
        while word != 0 {
            result[start + word.trailing_zeros() as usize] += weight;
            word &= word - 1;
        }
    }
    result
}

/// Runs honest Stages 1..=6 and emits a forged Stage 7 (`memory.bytecode`) for
/// non-halting `Single`/`Last` executions rejected upfront by the prover's halt check.
pub fn nonhalt_through_bytecode<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    advised: Option<&CheckedAdvisedExecution>,
) -> Vec<u8> {
    let log_t = witness.trace_exponent().unwrap();
    let log_k_ram = u8::try_from(witness.layout().log_K_ram()).unwrap();
    let checked = CheckedInputs::of_record_header(
        preprocessing.verifier(),
        statement,
        log_t,
        log_k_ram,
        RecordEntries::default(),
        witness.final_pc(),
        advised.is_some(),
    )
    .unwrap();
    let parameters = preprocessing.registered_parameters().unwrap();
    let set = S::transcript_parameter_set(&parameters);
    let mut transcript = commit_preamble::<S, BinaryJoltTranscript>(&checked, set).unwrap();
    if let Some(advised) = advised {
        advised
            .bind_chunk(&checked, set, advised.binding(), &mut transcript)
            .unwrap();
    }
    let mut wire = Wire::default();
    let family = checked.families().first_present().is_some()
        || checked.families().integer_placement().is_some();
    let geometry = BitsGeometry {
        log_rows: checked.log_T()
            + if family {
                checked.families().placement().log_committed_sheets()
            } else {
                checked.layout().log_sheets()
            },
    };
    let bits: Arc<[BitsRow]> = Arc::from(match witness.trace() {
        WitnessTraceRef::Narrow(t) => t.plane_view().bits().unwrap(),
        WitnessTraceRef::Wide(t) => t.plane_view().bits().unwrap(),
    });
    let (commitment, _state) = S::commit(
        preprocessing.prover_setup(),
        checked.preprocessing().hash_suite(),
        &parameters,
        geometry,
        checked.trace_opening(),
        &bits,
        &mut transcript,
    )
    .unwrap();
    let zero_counts = BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    };
    write_header(
        &checked,
        advised.map(CheckedAdvisedExecution::binding),
        &zero_counts,
        |l, k, b| {
            wire.append(l, k, b);
        },
    )
    .unwrap();
    commitment.send_commitment(|root, samples| {
        wire.append("trace.commitment", "digest", root);
        wire.fields("trace.commitment.samples", samples);
    });
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => {
            nonhalt_stages(preprocessing, &checked, trace, &mut transcript, &mut wire);
        }
        WitnessTraceRef::Wide(trace) => {
            nonhalt_stages(preprocessing, &checked, trace, &mut transcript, &mut wire);
        }
    }
    wire.into_bytes()
}

fn nonhalt_stages<S: BitsCommitmentProver, D: DigitWord>(
    preprocessing: &ProverPreprocessing<S>,
    checked: &CheckedInputs<'_, S>,
    trace: TraceRef<'_, D>,
    transcript: &mut BinaryJoltTranscript,
    wire: &mut Wire,
) {
    let view = trace.plane_view();
    let routes = RouteTensors::lane(checked.layout(), false).unwrap();
    let state = preprocessing.statics().proof_state(trace, &routes).unwrap();
    let backend = BinaryJoltBackend::<F128, D>::optimized();
    let mut kernels =
        KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(&backend, Box::new(view), state);
    let mut vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
    let outer = CpuBackend
        .outer_stream(checked, &mut kernels, view, transcript, &mut vectors, wire)
        .unwrap();
    let slots = CpuBackend
        .router_slots_stream(checked, &mut kernels, view, transcript, &outer, wire)
        .unwrap();
    let empty = Default::default();
    let (_rc_vals, cycles) = CpuBackend
        .router_cycles_stream(
            checked,
            &mut kernels,
            LinkWitness {
                witness: view,
                records: Vec::new(),
                advice: &[],
                straddle_order: Default::default(),
                straddles: &empty,
            },
            (transcript, &mut vectors, wire),
            &outer,
            &slots,
        )
        .unwrap();
    let read = CpuBackend
        .memory_read_stream(
            checked,
            &mut kernels,
            (transcript, &mut vectors, wire),
            MemoryReadInputs {
                port_prefix: None,
                witness: view,
                router_slots: &slots,
                router_cycles: &cycles,
                memory: None,
            },
        )
        .unwrap();
    let image = match checked.program_shape() {
        ProgramShape::Committed(_) if !checked.role().has_input() => Some(
            CpuBackend
                .memory_image_stream(
                    checked,
                    &mut kernels,
                    view,
                    (transcript, wire),
                    &slots,
                    &read,
                )
                .unwrap(),
        ),
        _ => None,
    };
    let address = read.a_ram().unwrap();
    let bit = &slots.x[..6];
    let requests = continuation::requests_with(checked, address, bit, transcript, |input| {
        assert!(input, "nonhalt_through_bytecode only handles Single/Last");
        let id = checked
            .continuation()
            .unwrap()
            .snapshot_in()
            .copied()
            .unwrap();
        let cols = snapshot_columns(id, view.initial_ram(), address);
        wire.fields("snapshot.in", cols.as_ref());
        Ok(cols)
    })
    .unwrap();
    let value = CpuBackend
        .memory_value_stream(
            checked,
            &mut kernels,
            (transcript, wire),
            MemoryValueInputs {
                witness: view,
                router_slots: &slots,
                memory_read: &read,
                memory_image: image.as_ref(),
                snapshots: &requests.evaluations,
                advice: AdvisedRam::default(),
            },
        )
        .unwrap();
    emit_forged_memory_bytecode(
        checked,
        &mut kernels,
        (transcript, wire),
        MemoryBytecodeInputs {
            witness: view,
            router_slots: &slots,
            router_cycles: &cycles,
            memory_read: &read,
            memory_value: &value,
            bigint_lanes: None,
        },
        |_, _, _| Ok(()),
    )
    .unwrap();
}

/// Emits a `spartan.outer` proof declaring `records` with an explicit set of
/// load-straddle count cycles (so duplicate or extraneous straddles hit the
/// verifier's `spartan.outer` bit-3 equality directly).
pub fn outer_with_straddle_loads<S: BitsCommitmentProver>(
    preprocessing: &ProverPreprocessing<S>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    records: RecordEntries,
    load_cycles: &[usize],
) -> Vec<u8> {
    let log_t = witness.trace_exponent().unwrap();
    let log_k_ram = u8::try_from(witness.layout().log_K_ram()).unwrap();
    let checked = CheckedInputs::of_record_header(
        preprocessing.verifier(),
        statement,
        log_t,
        log_k_ram,
        records,
        witness.final_pc(),
        false,
    )
    .unwrap();
    let parameters = preprocessing.registered_parameters().unwrap();
    let mut transcript = commit_preamble::<S, BinaryJoltTranscript>(
        &checked,
        S::transcript_parameter_set(&parameters),
    )
    .unwrap();
    let mut wire = Wire::default();
    let log_rows = checked.log_T() + checked.families().placement().log_committed_sheets();
    let mut bits = match witness.trace() {
        WitnessTraceRef::Narrow(t) => t.plane_view().bits().unwrap().to_vec(),
        WitnessTraceRef::Wide(t) => t.plane_view().bits().unwrap().to_vec(),
    };
    bits.resize(1usize << log_rows, BitsRow::default());
    let bits: Arc<[BitsRow]> = Arc::from(bits);
    let (commitment, _state) = S::commit(
        preprocessing.prover_setup(),
        checked.preprocessing().hash_suite(),
        &parameters,
        BitsGeometry { log_rows },
        checked.trace_opening(),
        &bits,
        &mut transcript,
    )
    .unwrap();
    let zero_counts = BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    };
    write_header(&checked, None, &zero_counts, |l, k, b| {
        wire.append(l, k, b);
    })
    .unwrap();
    commitment.send_commitment(|root, samples| {
        wire.append("trace.commitment", "digest", root);
        wire.fields("trace.commitment.samples", samples);
    });
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => outer_with_loads(
            preprocessing,
            &checked,
            trace,
            load_cycles,
            &mut transcript,
            &mut wire,
        ),
        WitnessTraceRef::Wide(trace) => outer_with_loads(
            preprocessing,
            &checked,
            trace,
            load_cycles,
            &mut transcript,
            &mut wire,
        ),
    }
    wire.into_bytes()
}

fn outer_with_loads<S: BitsCommitmentProver, D: DigitWord>(
    preprocessing: &ProverPreprocessing<S>,
    checked: &CheckedInputs<'_, S>,
    trace: TraceRef<'_, D>,
    load_cycles: &[usize],
    transcript: &mut BinaryJoltTranscript,
    wire: &mut Wire,
) {
    let _ = adjust_linear;
    let view = trace.plane_view();
    let routes = RouteTensors::lane(checked.layout(), false).unwrap();
    let state = preprocessing.statics().proof_state(trace, &routes).unwrap();
    let reader = state.cycle_reader(view).unwrap();
    let cycles = view.cycle_count();
    let mask = 1_u64 << (CONTROL_RESIDUAL + CrossingControl::BIT);
    let support = CycleSupport::from_entries(
        load_cycles
            .iter()
            .map(|&cycle| (cycle, F128::one()))
            .collect(),
    )
    .unwrap();
    let overrides = (!support.is_empty()).then_some(&support);
    let split = LaneSplit::collect_with_overrides(
        cycles,
        |cycle| reader.lane(cycle).map(|lane| lane.lane_values()),
        overrides,
        |cycle| {
            let mut lane = reader.lane(cycle)?;
            lane.0[0] ^= mask;
            Ok(lane.lane_values())
        },
    )
    .unwrap();
    let mut vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
    let (batch, challenges) = spartan::lane::draw(
        checked,
        transcript,
        &mut vectors.writing(|word| wire.append("spartan.f2", "nonce", &word.to_le_bytes())),
    )
    .unwrap();
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let mut recorder = StreamRecorder::new(wire, "spartan.outer").derived_inputs();
    let (prelude, _) = batch
        .begin_batch(&inputs, &challenges, &mut recorder, transcript)
        .unwrap();
    let mut core = OuterLaneRowsCore::from_words(
        split.words,
        split.flags,
        split.irregular,
        batch.spartan_outer.tau(),
    )
    .unwrap();
    let _proved = prove_batch(
        &prelude,
        &mut [&mut DishonestRounds(&mut core)],
        &mut SequentialRounds,
        &mut recorder,
        transcript,
    )
    .unwrap();
    let [az, bz, cz] = core.final_values().unwrap();
    let values = SpartanOuterOutputClaims { az, bz, cz };
    let claims = spartan_lane_verify::expand(&values);
    let _ = recorder
        .finish(&batch.opening_values(&claims), transcript)
        .unwrap();
}

pub(super) fn emit_forged_memory_read<
    S: BitsCommitmentProver,
    T: PreparedTranscript,
    D: DigitWord,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, vectors, wire): (&mut T, &mut VectorProver, &mut Wire),
    inputs: MemoryReadInputs<'_>,
) -> Result<(), BinaryJoltProverError> {
    let prepared = {
        let mut phases = vectors.writing(|word| {
            wire.append("memory.read.phase", "nonce", &word.to_le_bytes());
        });
        memory::read::prepare_memory_read(
            checked,
            transcript,
            &mut phases,
            inputs.router_slots,
            inputs.memory,
            inputs.router_cycles,
        )?
    };
    let batch = prepared.batch;
    let mut recorder = StreamRecorder::new(wire, "memory.read").derived_inputs();
    let (prelude, _) = batch
        .begin_batch(
            &prepared.claims,
            &prepared.challenges,
            &mut recorder,
            transcript,
        )
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut regs = kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            RegistersReadCheckingPrepare.prepare_with_plane(
                session,
                inputs.witness,
                ProverInputs {
                    relation: &batch.registers_read_checking,
                    claims: &prepared.claims.registers_read_checking,
                    points: &prepared.points.registers_read_checking,
                    challenges: &prepared.challenges.registers_read_checking,
                },
            )
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut ram = kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            RamReadCheckingPrepare.prepare_with_plane(
                session,
                inputs.witness,
                ProverInputs {
                    relation: &batch.ram_read_checking,
                    claims: &prepared.claims.ram_read_checking,
                    points: &prepared.points.ram_read_checking,
                    challenges: &prepared.challenges.ram_read_checking,
                },
            )
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut out_check = batch
        .ram_output_check
        .as_ref()
        .map(|relation| {
            kernels.apply_state(WithState(|session: &mut BinaryProofState<D>| {
                RamOutputCheckPrepare.prepare_with_plane(
                    session,
                    inputs.witness,
                    ProverInputs {
                        relation,
                        claims: prepared.claims.ram_output_check.as_ref().unwrap(),
                        points: prepared.points.ram_output_check.as_ref().unwrap(),
                        challenges: prepared.challenges.ram_output_check.as_ref().unwrap(),
                    },
                )
            }))
        })
        .transpose()
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut r0 = DishonestRounds(&mut *regs);
    let mut r1 = DishonestRounds(&mut *ram);
    let mut r2 = out_check.as_mut().map(|k| DishonestRounds(&mut **k));
    let mut members: Vec<&mut dyn ProveRounds<F128>> = vec![&mut r0, &mut r1];
    if let Some(r2) = r2.as_mut() {
        members.push(r2);
    }
    let _proved = prove_batch(
        &prelude,
        &mut members,
        &mut SequentialRounds,
        &mut recorder,
        transcript,
    )
    .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let reg_out = regs
        .output_claims(&prepared.claims.registers_read_checking)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let ram_out = ram
        .output_claims(&prepared.claims.ram_read_checking)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let output_out = out_check
        .as_mut()
        .map(|k| k.output_claims(prepared.claims.ram_output_check.as_ref().unwrap()))
        .transpose()
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let port_ra = ram_out.port_ra.clone();
    let port_wa = ram_out.port_wa.clone();
    let claims = MemoryReadBatchOutputClaims {
        registers_read_checking: reg_out,
        ram_read_checking: ram_out,
        ram_output_check: output_out,
    };
    let _ = recorder
        .finish(&claims.native_values(), transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    for (label, values) in [("memory.read.ra", &port_ra), ("memory.read.wa", &port_wa)] {
        for value in values {
            wire.append(label, "output", &value.to_raw().to_le_bytes());
            transcript.append(value);
        }
    }
    Ok(())
}
