#![expect(
    clippy::unwrap_used,
    reason = "fixture construction must succeed in tests"
)]

mod lifecycle;

use std::sync::Arc;

use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_prover::prover::{CpuBackend, ProvingBackend, ResidentRowHandle, TraceCommit};
use binary_jolt_verifier::bitz::bridge::coverage::membership_phase;
use binary_jolt_verifier::bitz::front::plan_records;
use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
use binary_jolt_verifier::bitz::plan::BitzPlan;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::params::TraceOpening;
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::F128;

use super::commit::ResidentTraceLease;
use super::coverage::{
    derive_resident_m_advice, keccak_gather_geometry, register_resident_m_coverage,
    PrefixGatherRegistry, ResidentHashGather, ResidentXGather,
};
use super::registration::MRegistrationPlan;
use super::setup::{FrontError, ProviderCheck, ZHistoryExpectation};
use crate::device::mixed::arena::{Arena, MIB};
use crate::device::mixed::graph::Control;
use crate::device::whir::FoldedWhirError;

fn sample_plan_and_placement() -> (RecordPlacement, BitzPlan) {
    let config = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(4, 5, 0, config).unwrap();
    let counts = MOpcode::ALL.map(|op| match op {
        MOpcode::MUL => 6,
        MOpcode::DIV => 2,
        _ => 0,
    });
    let placement = RecordPlacement::new(&layout, 9, &counts, &[])
        .unwrap()
        .with_live_counts(&counts)
        .unwrap();
    let plan = plan_records(placement.counts(), 9).unwrap().unwrap();
    (placement, plan)
}

// keep: (a) ResidentSetup transitions Front -> Validated -> ReadyForOuter -> Reduced -> open and rejects invalid mutations
#[test]
fn i3_resident_setup_lifecycle_and_fail_closed_checks() {
    lifecycle::check_transitions();
}

// keep: (c) M staging registration matches CPU RegisteredCoverage oracle in [344, 408) MiB and enforces caps and empty omission
#[test]
fn i3_m_registration_matches_cpu_oracle_and_enforces_ic_caps() {
    let (placement, _) = sample_plan_and_placement();
    let mut tape = recorded_fixture(b"i3 m registration");
    let phases = PhaseTable::for_phases(membership_phase(&placement)).unwrap();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    let cov =
        register_resident_m_coverage(&placement, &[], 5, 4096, (&mut tape, &mut vectors)).unwrap();
    let plan = cov.plan.as_ref().unwrap();
    let arena = Arena::control(Control::Eth).unwrap();
    let slab = arena.lease("registration").unwrap();
    let proof_slab = arena.lease("proof").unwrap();
    assert_eq!(plan.terms_span.offset, slab.bytes.start);
    assert!(plan.end_bytes <= slab.bytes.end);
    assert!(plan.cursors_sealed);
    assert_eq!(plan.terms_span.offset % 256, 0);
    assert_eq!(plan.directory_span.offset % 256, 0);
    assert_eq!(plan.pointer_scales_span.offset % 256, 0);
    assert_eq!(plan.cursors_span.offset % 256, 0);
    plan.matches_oracle(cov.registered.gathers()).unwrap();

    // Remaining staging above the arena "proof" cap (83 MiB) fails closed.
    let proof_cap = proof_slab.bytes.end - proof_slab.bytes.start;
    assert_eq!(proof_cap, 83 * MIB);
    assert_eq!(
        MRegistrationPlan::build(&placement, cov.registered.gathers(), 5, proof_cap + 1)
            .unwrap_err(),
        FrontError::StagingOverflow
    );

    // Empty M omits staging child and rejects non-empty gathers.
    let config = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(4, 5, 0, config).unwrap();
    let zeros = [0u64; MOpcode::ALL.len()];
    let empty_placement = RecordPlacement::new(&layout, 9, &zeros, &[]).unwrap();
    assert!(MRegistrationPlan::build(&empty_placement, &[], 5, 0)
        .unwrap()
        .is_none());
    assert_eq!(
        MRegistrationPlan::build(&empty_placement, cov.registered.gathers(), 5, 0).unwrap_err(),
        FrontError::EmptyMForbiddenAccess
    );

    // Resident M advice derivation delegates to verifier advice_claims without host HostMembers.
    let empty_advice = derive_resident_m_advice(&placement, &NormalizedLeaves::default()).unwrap();
    assert_eq!(empty_advice, Vec::new());
}

// keep: (e) PrefixGatherRegistry enforces M -> X -> Hash order, slot layout, r_bit width, and Z provider bounds
#[test]
fn i3_prefix_gather_registry_order_and_provider_checks() {
    let (placement, _) = sample_plan_and_placement();
    let mut tape = recorded_fixture(b"i3 prefix registry");
    let phases = PhaseTable::for_phases(membership_phase(&placement)).unwrap();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    let cov =
        register_resident_m_coverage(&placement, &[], 9, 0, (&mut tape, &mut vectors)).unwrap();

    for records in [0, 4, 5] {
        assert_eq!(
            keccak_gather_geometry(KeccakPartition::Sponge, records)
                .unwrap()
                .records,
            records
        );
    }
    assert_eq!(
        keccak_gather_geometry(KeccakPartition::Sponge, 33).err(),
        Some(FrontError::ProviderMismatch)
    );
    let geom = keccak_gather_geometry(KeccakPartition::Sponge, 9).unwrap();
    let provider = ProviderCheck {
        provider: geom.provider,
        words: geom.words,
        log_records: 9,
        live: 10,
        max_cycle: 120,
    };
    let z_hist = ZHistoryExpectation {
        trace_len: 512,
        providers: vec![provider],
    };
    let hash_gather = ResidentHashGather {
        generation: 9,
        geometries: vec![geom],
        providers: vec![provider],
        bigint_ported: 2,
        trace_len: 512,
        completion_id: 77,
    };

    let mut reg = PrefixGatherRegistry::new(9).unwrap();
    // Zero-provider verifier semantics: no memory slot when no providers exist.
    assert_eq!(reg.port_slot_layout(), (0, 0, 0));
    reg.register_m(cov.plan).unwrap();
    assert_eq!(
        reg.register_m(None).unwrap_err(),
        FrontError::RegistrationOrder
    );
    reg.register_x(ResidentXGather {
        generation: 9,
        placement: [7; 32],
        gather_count: 4,
        ported_delta_slots: 2,
        completion_id: 55,
    })
    .unwrap();
    // Wrong Keccak lane_bits fails closed.
    let mut bad_lane = hash_gather.clone();
    bad_lane.geometries[0].lane_bits = 64;
    assert_eq!(
        reg.register_hash(bad_lane, &z_hist).unwrap_err(),
        FrontError::ProviderMismatch
    );
    reg.register_hash(hash_gather.clone(), &z_hist).unwrap();
    assert_eq!(reg.port_slot_layout(), (1, 2, 1));
    assert_eq!(
        reg.seal_exits(&[F128::from_raw(1); 5]).unwrap_err(),
        FrontError::OuterPointShape
    );
    reg.seal_exits(&[F128::from_raw(2); 6]).unwrap();
    assert!(reg.r_bit().is_some());

    // Registrations after sealing are rejected.
    let mut sealed_empty = PrefixGatherRegistry::new(9).unwrap();
    sealed_empty.seal_exits(&[F128::from_raw(2); 6]).unwrap();
    assert_eq!(
        sealed_empty.register_m(None).unwrap_err(),
        FrontError::RegistrationOrder
    );
    assert_eq!(
        sealed_empty
            .register_x(ResidentXGather {
                generation: 9,
                placement: [7; 32],
                gather_count: 1,
                ported_delta_slots: 1,
                completion_id: 55,
            })
            .unwrap_err(),
        FrontError::RegistrationOrder
    );

    // Mismatched bigint_ported count is rejected.
    let mut reg2 = PrefixGatherRegistry::new(9).unwrap();
    assert_eq!(
        reg2.register_hash(hash_gather, &z_hist).unwrap_err(),
        FrontError::ProviderMismatch
    );
}

// keep: (e) private resident trace commit rejects foreign handles and CPU fallback without touching host rows
#[test]
fn i3_private_resident_commit_checks_handle_and_refuses_cpu() {
    let foreign = ResidentRowHandle::new(123_u64);
    assert_eq!(
        ResidentTraceLease::from_handle(foreign).err(),
        Some(FoldedWhirError::Binding)
    );
    let mut tape = recorded_fixture(b"i3 resident commit");
    let commit = TraceCommit::<WhirBits> {
        setup: &(),
        suite: HashSuite::Sha3_256,
        parameters: &Default::default(),
        geometry: BitsGeometry { log_rows: 4 },
        trace_opening: TraceOpening::Public,
    };
    let refused =
        CpuBackend.commit_resident_trace(commit, ResidentRowHandle::new(Arc::new(0u8)), &mut tape);
    assert!(refused.is_err());

    #[cfg(not(feature = "cuda"))]
    {
        use crate::backend::History;
        use crate::device::emulation;
        use crate::device::whir::ClaimedRows;
        use crate::device::Shape;
        use crate::CudaBackend;
        use binary_jolt_pcs::backend::CheckedCommitShape;
        use std::sync::Mutex;

        emulation::enable();
        let log_rows = 8usize;
        let rows = 1usize << log_rows;
        let commit_shape = CheckedCommitShape::trace(
            BitsGeometry { log_rows },
            Default::default(),
            TraceOpening::Public,
        )
        .unwrap()
        .with_hash_suite(HashSuite::Sha3_256);
        let mut shape = Shape::new(log_rows as u32, 1, Vec::new());
        shape.commit(&commit_shape).unwrap();
        let backend = CudaBackend::emulated(&shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let ctx = session.context();
        let enrolled = session.begin_resident_generation(7, 99).unwrap();
        let claimed = ClaimedRows::claim(ctx.whir_workspace(), rows).unwrap();
        let committed_rows = ctx
            .device()
            .plan
            .regions()
            .iter()
            .find(|(r, _)| r.name == "committed rows")
            .map(|(r, off)| (*off, r.bytes))
            .unwrap();
        let mut lease = ResidentTraceLease::new(
            ctx,
            &enrolled,
            claimed,
            7,
            99,
            enrolled.owner_id,
            vec![committed_rows],
        )
        .unwrap();
        lease.synchronize_ready(ctx, &enrolled).unwrap();

        // Wrong owner, wrong nonzero generation, and unenrolled ready_event fail closed.
        let mut wrong_owner = enrolled.clone();
        wrong_owner.owner_id += 1;
        assert_eq!(
            lease.validate(ctx, &wrong_owner, rows),
            Err(FoldedWhirError::Binding)
        );
        let mut wrong_gen = enrolled.clone();
        wrong_gen.active_generation = 8;
        assert_eq!(
            lease.validate(ctx, &wrong_gen, rows),
            Err(FoldedWhirError::Binding)
        );
        let mut no_event = enrolled.clone();
        no_event.ready_events.clear();
        assert_eq!(
            lease.synchronize_ready(ctx, &no_event),
            Err(FoldedWhirError::Binding)
        );

        // Live range overlapping WHIR commit codeword fails closed with Overlap.
        let codeword = ctx
            .device()
            .plan
            .regions()
            .iter()
            .find(|(r, _)| r.name == "WHIR commit codeword")
            .map(|(r, off)| (*off, r.bytes))
            .unwrap();
        lease.live_ranges = vec![codeword];
        assert!(matches!(
            lease.validate(ctx, &enrolled, rows),
            Err(FoldedWhirError::Overlap { .. })
        ));

        // Poisoning the active generation fails subsequent validation and re-enrollment.
        lease.live_ranges = vec![committed_rows];
        session.poison_resident_generation(7);
        assert_eq!(
            lease.validate(ctx, &session.resident_session_binding(), rows),
            Err(FoldedWhirError::Binding)
        );
        assert_eq!(
            session.begin_resident_generation(7, 100).err(),
            Some(FoldedWhirError::Binding)
        );

        // Strict History::commit_resident refuses untracked ingress; non-strict observes actual telemetry (no fabricated H2D).
        let mut history = History::default();
        let hist_arc = Arc::new(Mutex::new(History::default()));
        assert!(history
            .commit_resident(&lease, true, 1, false, Arc::downgrade(&hist_arc))
            .is_err());
        let non_strict = history
            .commit_resident(&lease, false, 1, false, Arc::downgrade(&hist_arc))
            .unwrap();
        assert_eq!(non_strict.resident_ready_event, Some(99));
        assert_eq!(history.proofs[non_strict.proof].events.len(), 1);
        assert_eq!(
            history.proofs[non_strict.proof].events[0].traffic.h2d_bytes,
            0
        );
    }
}
