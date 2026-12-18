use super::{
    occupied, proof, prove_with_untrusted_advice_in, strict_shape_for, BinaryJoltBackend,
    CpuBackend, HashSuite, Occupied, SourcePreparation,
};
use crate::backend::{AdmittedArithmetic, ProofBinding, ProofExecution};
use crate::device::schedule::bigint::{stage_resident_bigint_slots, BigintPortLayout};
use crate::device::{GpuError, OpError, ProofContext};
use crate::CudaBackend;
use binary_jolt_prover::prover::bigint::{admit_advised_for_test, prove_shared_front_for_test};
use binary_jolt_prover::prover::ProvingBackend;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::verifier::{verify, VerifyRequest};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use std::sync::{Arc, PoisonError};

pub(super) fn check(suite: HashSuite) {
    let advice_bytes = [0u8; 8];
    let Occupied {
        pre,
        statement,
        witness,
        facts,
        cpu_proof,
        plan,
    } = occupied(suite);
    let checked = proof::inspect_checked(&cpu_proof, pre.verifier(), &statement).unwrap();
    let shape = plan.shape();
    let bitz_layouts = shape.bitz_layouts_for(checked.families()).unwrap();
    assert!(bitz_layouts.is_placed());
    assert!(bitz_layouts.fault_slot().is_some());
    let bigint_ports = shape.bigint_ports_for(checked.families()).unwrap();
    let ported_count = checked
        .families()
        .bigint_placement()
        .unwrap()
        .ported()
        .count();
    assert!(!bigint_ports.staged_views.is_empty());
    let cycles_layout = bigint_ports.cycles.as_ref().unwrap();
    assert_eq!(cycles_layout.num_classes, ported_count);
    let single_shape = strict_shape_for(&pre, &checked, true).unwrap();
    let single_ports = single_shape.bigint_ports_for(checked.families()).unwrap();
    assert!(!single_ports.staged_views.is_empty());
    assert_eq!(
        single_ports.cycles.as_ref().unwrap().num_classes,
        ported_count
    );
    let mem_layouts = shape.memory_layouts_for(checked.families());
    assert!(mem_layouts.covers_hosted_ports(&checked));
    assert!(mem_layouts.declared_records());
    assert!(mem_layouts.declared_hosted_ports());
    assert!(!checked.port_links().flags.is_empty() && !checked.port_links().classes.is_empty());
    assert!(shape
        .router_layouts_for(checked.families())
        .cycles
        .is_some());

    let backend = CudaBackend::backed(shape).unwrap();
    let session = plan.session(&backend).unwrap();
    assert!(session.stage_image(&pre));

    use crate::device::replay::PreparationError;
    use binary_jolt_prover::error::BinaryJoltProverError;
    use binary_jolt_prover::prover::{BoundSourcePayload, SourceTicket, SourceTicketBinding};

    struct Foreign(SourceTicketBinding);
    impl BoundSourcePayload for Foreign {
        fn ticket_binding(&self) -> SourceTicketBinding {
            self.0
        }
    }
    let ticket = SourceTicket::new(Foreign(
        SourceTicketBinding::from_checked(&checked).unwrap(),
    ));
    let resident = session.with_resident_replay(ticket);
    for _ in 0..2 {
        let result = prove_with_untrusted_advice_in(
            &pre,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
            &resident,
            &advice_bytes,
            SourcePreparation::Cpu,
        );
        assert!(matches!(result, Err(BinaryJoltProverError::Device(ref err))
        if matches!(err.downcast_ref(), Some(PreparationError::ForeignTicket))));
    }
    assert_eq!(session.device_work().ingress, 0);
    drop(resident);

    assert!(
        session
            .track_resident_ingress(&checked, 7, 42, || Ok(()))
            .is_err(),
        "no-op replay ingress must be rejected in strict mode"
    );

    let (checked, witness_admission) =
        admit_advised_for_test(&pre, &statement, &witness, &advice_bytes).unwrap();
    let (family_witness, admitted_rows) = witness_admission.family_for_test().unwrap();
    let cycles = facts.len();
    let proof_scope = ProofScope::fixture().unwrap();
    let _ = session
        .begin_strict_release_cut(checked.families().clone())
        .unwrap();
    assert!(ProvingBackend::promote_bigint_resident(
        &session,
        &checked,
        proof_scope,
        family_witness,
    )
    .is_err());
    // Keep the binding alive but leave the session unscoped to exercise `for_proof`.
    let bind = |proof| {
        let binding = Arc::new(ProofBinding {
            ram_ports: Default::default(),
            compact_ports: Default::default(),
            proof,
            diagnostic: session.diagnostic(),
            admission: Arc::downgrade(checked.shared_io()),
            rows: Some(Arc::downgrade(admitted_rows)),
            thread: std::thread::current().id(),
            program: *checked.preprocessing().program().binding_digest(),
            resident_generation: Some(proof as u64 + 1),
            resident_ready_event: Some(proof as u64 + 1),
            history: Arc::downgrade(&session.proofs),
        });
        {
            let mut history = session
                .proofs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            history.proofs.push(ProofExecution {
                session: session.session_id(),
                proof,
                cut: None,
                scope: None,
                integer: true,
                image: false,
                diagnostic: binding.diagnostic,
                events: Vec::new(),
            });
            history.bindings.push(Arc::downgrade(&binding));
        }
        binding
    };
    let live_binding = bind(0);
    assert!(session.binding.is_none());
    let ctx = session.context();
    let offset = crate::device::whir::rows_offset(&ctx.device().plan, admitted_rows.len()).unwrap();
    let claim = crate::device::whir::stage_rows(
        ctx,
        offset,
        admitted_rows.len(),
        admitted_rows.as_flattened(),
    )
    .unwrap();
    let expand = shape.expand_layout_for(checked.families()).unwrap();
    // The fixture leases only words and indices. Native expansion also
    // holds the RAM trace while the shared BitZ front leases its scratch.
    let ram_trace = ctx
        .reserve(shape.memory_trace().unwrap(), cycles / 2)
        .unwrap();
    let mut expanded = expand.lease(ctx).unwrap();
    let mut indices = vec![0u32; cycles];
    let mut cols = vec![vec![0u64; cycles]; expanded.words().len()];
    use binary_jolt_kernels::source::layout::TraceLayout;
    for (c, fact) in facts.iter().enumerate() {
        indices[c] = fact.bytecode_index;
        cols[TraceLayout::rs1_value()][c] = fact.rs1_value;
        cols[TraceLayout::rs2_value()][c] = fact.rs2_value;
        cols[TraceLayout::rd_pre_value()][c] = fact.rd_pre_value;
        cols[TraceLayout::inc_word()][c] = fact.rd_pre_value ^ fact.rd_post_value;
    }
    ctx.write_host(expanded.index(), &indices).unwrap();
    for (table, col) in expanded.words().iter().zip(&cols) {
        ctx.write_host(table, col).unwrap();
    }
    expanded = expanded
        .with_fixture_rows(checked.layout(), cycles, claim.share())
        .bind_proof(proof_scope);
    *session
        .expanded
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = Some(expanded);

    let (family_witness, _) = witness_admission.family_for_test().unwrap();
    assert!(
        ProvingBackend::promote_bigint_resident(&session, &checked, proof_scope, family_witness)
            .is_err(),
        "unscoped resident proof must refuse host bigint fallback for {suite:?}"
    );
    // Promotion must find the staged tables without a manually attached bigint session.
    assert!(session
        .stage_resident_replay_bigint_for_test(&checked, proof_scope, family_witness)
        .unwrap());

    let mut cpu_t = BinaryJoltTranscript::new_with_seed(&[17u8; 32].into(), &0_u64, [0; 32]);
    let mut cpu_v = VectorProver::for_statement(checked.phase_plan().unwrap());
    let (cpu_run, cpu_front, cpu_splits) = prove_shared_front_for_test(
        &checked,
        &witness_admission,
        &witness,
        proof_scope,
        &CpuBackend,
        &mut cpu_t,
        &mut cpu_v,
    )
    .unwrap();

    let mut gpu_t = BinaryJoltTranscript::new_with_seed(&[17u8; 32].into(), &0_u64, [0; 32]);
    let mut gpu_v = VectorProver::for_statement(checked.phase_plan().unwrap());
    let (gpu_run, gpu_front, gpu_splits) = prove_shared_front_for_test(
        &checked,
        &witness_admission,
        &witness,
        proof_scope,
        &session,
        &mut gpu_t,
        &mut gpu_v,
    )
    .unwrap();
    drop(ram_trace);

    let gpu_arith = gpu_run.as_ref().unwrap().arithmetic_proof().unwrap();
    let cpu_arith = cpu_run.as_ref().unwrap().arithmetic_proof().unwrap();
    assert_eq!(
        gpu_arith.prime_nonce, cpu_arith.prime_nonce,
        "prime_nonce mismatch for {suite:?}"
    );
    assert_eq!(
        gpu_arith.piop, cpu_arith.piop,
        "piop mismatch for {suite:?}"
    );
    assert_eq!(
        gpu_arith.partials, cpu_arith.partials,
        "partials mismatch for {suite:?}"
    );
    assert_eq!(
        gpu_front, cpu_front,
        "shared front bytes mismatch for {suite:?}"
    );
    assert_eq!(
        gpu_splits, cpu_splits,
        "Keccak split values mismatch for {suite:?}"
    );
    assert_eq!(
        gpu_arith.exponent, cpu_arith.exponent,
        "BitZ proof bytes mismatch for {suite:?}"
    );
    assert_eq!(
        FieldTranscript::<F128>::challenge(&mut gpu_t).unwrap(),
        FieldTranscript::<F128>::challenge(&mut cpu_t).unwrap(),
        "post-front transcript mismatch for {suite:?}"
    );

    use crate::device::telemetry::Producer;
    let payload_events: Vec<_> = session
        .proofs
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .proofs
        .first()
        .unwrap()
        .events
        .iter()
        .filter(|e| e.producer == Producer::WitnessPayload)
        .cloned()
        .collect();
    assert!(
        !payload_events.is_empty()
            && payload_events.iter().all(|e| {
                e.traffic.launches > 0
                    && e.traffic.h2d_bytes == 0
                    && e.traffic.d2h_bytes == 0
            }),
        "strict WitnessPayload must scatter on device with zero H2D for {suite:?}: {payload_events:?}"
    );

    let pre_open = session.strict_release_completions();
    assert_eq!(pre_open.keccak_layers, 12);
    assert!(
        !pre_open.published && pre_open.front >= 1 && pre_open.shared_ticks >= 1,
        "expected real front + shared ticks receipts for {suite:?}: {pre_open:?}"
    );

    let admitted_arith = AdmittedArithmetic::from_checked(&checked).unwrap();
    // The front-only fixture must transfer the sparse lease as outer and reduce do.
    let placed = session.placed_sparse.lock().unwrap().take().unwrap();
    session.retain_placed(placed).unwrap();
    drop(session.placed_for_reduction(proof_scope).unwrap().unwrap());
    session
        .record_strict_bigint_family_reduction(proof_scope)
        .unwrap();
    session.note_reduce_family_completion();
    session.note_whir_commit_completion();
    session
        .record_strict_bigint_whir_close(Some(proof_scope))
        .unwrap();
    session.note_whir_main_open_completion();
    session.verify_strict_release_after_main_open().unwrap();
    if let Some(aux_source) = admitted_arith.auxiliary() {
        assert!(shape.admits_auxiliary(checked.families(), aux_source));
        let after_main = session.strict_release_completions();
        assert!(
            !after_main.published
                && after_main.front >= 1
                && after_main.shared_ticks >= 1
                && after_main.whir_commit == 1
                && after_main.whir_open == 1
                && after_main.whir_aux_open == 0,
            "unexpected post-main strict release receipts for {suite:?}: {after_main:?}"
        );
        assert!(
            session.verify_strict_release_completions().is_err(),
            "full close must fail before auxiliary WHIR open for {suite:?}"
        );
        session
            .record_strict_bigint_auxiliary_open(aux_source)
            .unwrap();
        session.note_whir_aux_open_completion();
    }
    let _ = session.finish_strict_bigint(proof_scope).unwrap();
    drop(gpu_run);
    let snap = session.verify_strict_release_completions().unwrap();
    assert!(
        snap.published
            && snap.front >= 1
            && snap.shared_ticks >= 1
            && snap.whir_commit >= 1
            && snap.whir_open >= 1,
        "incomplete strict release receipts for {suite:?}: {snap:?}"
    );
    let (family_witness, _) = witness_admission.family_for_test().unwrap();
    let _ = session
        .begin_strict_release_cut(checked.families().clone())
        .unwrap();
    drop(live_binding);
    let _second_binding = bind(1);
    let second_scope = ProofScope::fixture().unwrap();
    {
        let mut trace = session.expanded.lock().unwrap();
        *trace = Some(trace.take().unwrap().bind_proof(second_scope));
    }
    assert!(session
        .stage_resident_replay_bigint_for_test(&checked, second_scope, family_witness)
        .unwrap());
    let promoted =
        ProvingBackend::promote_bigint_resident(&session, &checked, second_scope, family_witness)
            .unwrap();
    assert!(
        promoted.is_some(),
        "repeated cut on same descriptor must re-promote resident bigint views for {suite:?}"
    );
    // Reopening must release the arena without an explicit clear_resident_bigint call.
    drop(promoted);
    let mut second_t = BinaryJoltTranscript::new_with_seed(&[17u8; 32].into(), &0_u64, [0; 32]);
    let (_, second_front, second_splits) = prove_shared_front_for_test(
        &checked,
        &witness_admission,
        &witness,
        second_scope,
        &session,
        &mut second_t,
        &mut VectorProver::for_statement(checked.phase_plan().unwrap()),
    )
    .unwrap();
    assert_eq!(second_front, cpu_front);
    assert_eq!(second_splits, cpu_splits);
    assert_eq!(session.strict_release_completions().keccak_layers, 12);
    drop(session);
    let reopened = plan.session(&backend).unwrap();
    drop(reopened);

    let _ = verify(VerifyRequest::required_bytes(
        pre.verifier(),
        &statement,
        &cpu_proof,
    ))
    .unwrap();
}

pub(super) fn check_staged_views_release_while_promoted_is_held() {
    let Occupied {
        pre,
        statement,
        witness,
        plan,
        ..
    } = occupied(HashSuite::Sha3_256);
    let (checked, witness_admission) =
        admit_advised_for_test(&pre, &statement, &witness, &[0u8; 8]).unwrap();
    let (family_witness, admitted_rows) = witness_admission.family_for_test().unwrap();
    let shape = plan.shape();
    let bigint_ports = shape.bigint_ports_for(checked.families()).unwrap();
    assert!(!bigint_ports.staged_views.is_empty());

    let backend = CudaBackend::backed(shape).unwrap();
    let session = plan.session(&backend).unwrap();
    let proof_scope = ProofScope::fixture().unwrap();
    let _ = session
        .begin_strict_release_cut(checked.families().clone())
        .unwrap();
    let binding = Arc::new(ProofBinding {
        ram_ports: Default::default(),
        compact_ports: Default::default(),
        proof: 0,
        diagnostic: session.diagnostic(),
        admission: Arc::downgrade(checked.shared_io()),
        rows: Some(Arc::downgrade(admitted_rows)),
        thread: std::thread::current().id(),
        program: *checked.preprocessing().program().binding_digest(),
        resident_generation: Some(1),
        resident_ready_event: Some(1),
        history: Arc::downgrade(&session.proofs),
    });
    {
        let mut history = session
            .proofs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        history.proofs.push(ProofExecution {
            session: session.session_id(),
            proof: 0,
            cut: None,
            scope: None,
            integer: true,
            image: false,
            diagnostic: binding.diagnostic,
            events: Vec::new(),
        });
        history.bindings.push(Arc::downgrade(&binding));
    }
    assert!(session
        .stage_resident_replay_bigint_for_test(&checked, proof_scope, family_witness)
        .unwrap());
    let promoted =
        ProvingBackend::promote_bigint_resident(&session, &checked, proof_scope, family_witness)
            .unwrap()
            .unwrap();
    let held_session = session.resident_bigint_session(proof_scope).unwrap();

    // Before memory.bytecode releases resident bigint views, every staged view table is still held.
    let ctx = session.context();
    let fields = ctx.reserve(bigint_ports.prefix_fields, 1).unwrap();
    stage_resident_bigint_slots(&session, proof_scope, fields, 0, 1, 0).unwrap();
    session.clear_attached_bigint(Some(ProofScope::fixture().unwrap()));
    assert!(matches!(
        ctx.reserve(bigint_ports.prefix_fields, 1),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    for slot in &bigint_ports.staged_views {
        assert!(matches!(
            ctx.reserve(slot.headers, 1),
            Err(GpuError::Op(OpError::Taken { .. }))
        ));
    }

    // Releasing resident bigint at the end of memory.bytecode must free all four staged view
    // tables even while both the promoted ResidentBigintSource and a strong session Arc remain alive.
    session.clear_resident_bigint();
    assert!(held_session.views().is_empty());
    drop(ctx.reserve(bigint_ports.prefix_fields, 1).unwrap());
    reserve_staged_views(ctx, bigint_ports);
    drop((promoted, held_session, binding));
}

pub(super) fn reserve_staged_views(ctx: &ProofContext, bigint_ports: &BigintPortLayout) {
    assert!(!bigint_ports.staged_views.is_empty());
    for slot in &bigint_ports.staged_views {
        let headers = ctx.reserve(slot.headers, 1).unwrap();
        let old = ctx.reserve(slot.old, 1).unwrap();
        let deltas = ctx.reserve(slot.deltas, 1).unwrap();
        let fault = ctx.reserve(slot.fault, 1).unwrap();
        drop((headers, old, deltas, fault));
    }
}
