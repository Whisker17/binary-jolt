use super::*;

// keep: (b) both strict planners need ported Read and Value for occupied crossings.
// A retry must preserve its invocation reservation and keep I4 mask-63 closed.
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: native CUDA runner")]
fn z3_zicclsm_reachability_and_i4_gate() {
    use crate::device::StrictReleaseCapacities;
    use crate::{ContinuationCapacity, ContinuationCut};
    use binary_jolt_prover::plane::WitnessTraceRef;
    use binary_jolt_prover::state::BinaryProofState;

    let config = Configuration::RV64I.with(Addon::Zicclsm);
    let fixture = Fixture::new(config, LOG_T);
    let cpu = fixture.proof(&CpuBackend);
    let checked =
        inspect_checked(&cpu, fixture.preprocessing.verifier(), &fixture.statement).unwrap();
    let families = checked.families();
    assert!(
        families.straddle_records()[0].is_some() && families.straddle_records()[1].is_some(),
        "Zicclsm fixture must exercise both straddle load and store crossings"
    );
    let bytecode = fixture.preprocessing.bytecode();
    let capacity = ExpandCapacity::for_trace(u32::from(LOG_T), true, bytecode.rows().len());
    let geometry = BitsGeometry {
        log_rows: families.placement().log_rows(),
    };
    let commit =
        CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())
            .unwrap()
            .with_hash_suite(fixture.preprocessing.hash_suite());

    // Strict production single-proof planner accepts Zicclsm with occupied crossing records.
    let strict_shape = Shape::rv64i(
        &fixture.preprocessing,
        families,
        &commit,
        capacity,
        capacity.patches,
    )
    .unwrap();
    assert!(strict_shape.requires_device());
    assert!(strict_shape.router_layouts().crossings.is_some());
    assert!(strict_shape.has_reduce_cycles());
    assert!(fits(&strict_shape).unwrap().bytes() <= DEVICE_BYTES);

    // Strict production continuation planner also accepts Zicclsm with occupied crossings.
    let release_caps = StrictReleaseCapacities::from_checked(&checked).unwrap();
    let cont_shape = Shape::continuation(
        ContinuationCapacity {
            log_t: u32::from(LOG_T),
            statics: fixture
                .preprocessing
                .verifier()
                .program()
                .metadata()
                .geometry,
            advice: None,
            snapshot_log_words: 0,
            snapshot_slots: 0,
            expand: capacity,
            outer_patches: capacity.patches,
        },
        &[ContinuationCut {
            commit: &commit,
            families,
            bytecode,
            integer: None,
            prefix_members: release_caps.prefix_members,
            prefix_pairs: release_caps.prefix_pairs,
            projection: release_caps.projection,
            hosted_cycles: &release_caps.hosted_cycles,
            reduce_family: release_caps.reduce_family,
        }],
    )
    .unwrap();
    assert!(fits(&cont_shape).unwrap().bytes() <= DEVICE_BYTES);

    #[cfg(feature = "cuda")]
    let backend = CudaBackend::new(0, &strict_shape).unwrap();
    #[cfg(not(feature = "cuda"))]
    let backend = CudaBackend::emulated(&strict_shape).unwrap();
    let session = backend.session(&strict_shape).unwrap();
    let _ = session.memory_programs(&checked, true).unwrap();
    #[cfg(not(feature = "cuda"))]
    {
        let backend = CudaBackend::emulated(&cont_shape).unwrap();
        let _ = backend
            .session(&cont_shape)
            .unwrap()
            .memory_programs(&checked, true)
            .unwrap();
    }
    assert!(session.check_configuration(config).is_ok());
    assert!(session.check_program(bytecode).is_ok());
    assert!(session.check_configuration(Configuration::ALL_ON).is_err());

    // Independent pre-scatter reservation rejects stale publications from prior attempts.
    let scope = match fixture.witness.trace() {
        WitnessTraceRef::Narrow(t) => BinaryProofState::for_witness(t).unwrap().proof_scope(),
        WitnessTraceRef::Wide(t) => BinaryProofState::for_witness(t).unwrap().proof_scope(),
    };
    session.reserve_replay_invocation(scope, 101);
    assert_eq!(session.reserved_replay_invocation(scope), Some(101));
    #[cfg(not(feature = "cuda"))]
    {
        use binary_jolt_arith::straddle::Family;
        use binary_jolt_kernels::memory::ports::{
            RamPortAccess, RamPortEvents, RamPortId, RamPortWord,
        };
        let layout = checked.layout();
        let load = Family::StraddleLoad.ram_port_id();
        let store = Family::StraddleStore.ram_port_id();
        let port_events = RamPortEvents::new_straddles(
            1 << LOG_T,
            1 << layout.log_K_ram(),
            [
                (
                    2,
                    RamPortWord {
                        id: RamPortId {
                            family: load,
                            record: 0,
                            port: 0,
                            lane: 0,
                        },
                        address: 0,
                        access: RamPortAccess::Read { old: Some(0) },
                    },
                ),
                (
                    2,
                    RamPortWord {
                        id: RamPortId {
                            family: load,
                            record: 0,
                            port: 0,
                            lane: 1,
                        },
                        address: 1,
                        access: RamPortAccess::Read { old: Some(0) },
                    },
                ),
                (
                    3,
                    RamPortWord {
                        id: RamPortId {
                            family: store,
                            record: 0,
                            port: 0,
                            lane: 0,
                        },
                        address: 0,
                        access: RamPortAccess::Write {
                            old: Some(0),
                            delta: 1,
                        },
                    },
                ),
                (
                    3,
                    RamPortWord {
                        id: RamPortId {
                            family: store,
                            record: 0,
                            port: 0,
                            lane: 1,
                        },
                        address: 1,
                        access: RamPortAccess::Write {
                            old: Some(0),
                            delta: 1,
                        },
                    },
                ),
            ],
        )
        .unwrap();
        assert!(session.publish_leased_trace().is_some());
        let (maps_a, inv_a) = session
            .with_expanded_trace(|trace| {
                session
                    .ensure_crossing_maps(scope, &checked, trace, &port_events)
                    .unwrap()
                    .unwrap()
            })
            .unwrap();
        assert_eq!((maps_a.invocation(), inv_a), (101, 101));
        assert_eq!(
            session
                .crossing_maps_for(scope)
                .map(|(m, i)| (m.invocation(), i)),
            Some((101, 101))
        );
        // Retry B reserves a distinct invocation and clears attempt A's crossings.
        session.reserve_replay_invocation(scope, 202);
        assert_eq!(session.reserved_replay_invocation(scope), Some(202));
        assert!(session.crossing_maps_for(scope).is_none());
        // Late publication from attempt A must be rejected without clobbering retry B.
        session.publish_crossing_maps(maps_a);
        assert_eq!(session.reserved_replay_invocation(scope), Some(202));
        assert!(session.crossing_maps_for(scope).is_none());
        // Fresh publication under retry B succeeds.
        let (maps_b, inv_b) = session
            .with_expanded_trace(|trace| {
                session
                    .ensure_crossing_maps(scope, &checked, trace, &port_events)
                    .unwrap()
                    .unwrap()
            })
            .unwrap();
        assert_eq!((maps_b.invocation(), inv_b), (202, 202));
        assert_eq!(
            session
                .crossing_maps_for(scope)
                .map(|(m, i)| (m.invocation(), i)),
            Some((202, 202))
        );
    }
    #[cfg(feature = "cuda")]
    {
        session.reserve_replay_invocation(scope, 202);
        assert_eq!(session.reserved_replay_invocation(scope), Some(202));
        assert!(session.crossing_maps_for(scope).is_none());
    }

    // Bare shape without router layouts still refuses Zicclsm.
    let bare_shape = Shape::new(u32::from(LOG_T), 1, Vec::new());
    #[cfg(feature = "cuda")]
    let bare_backend = CudaBackend::new(0, &bare_shape).unwrap();
    #[cfg(not(feature = "cuda"))]
    let bare_backend = CudaBackend::emulated(&bare_shape).unwrap();
    let bare_session = bare_backend.session(&bare_shape).unwrap();
    assert!(bare_session.check_configuration(config).is_err());

    #[cfg(feature = "cuda")]
    {
        assert!(session.stage_image(&fixture.preprocessing));
        let gpu = fixture.proof(&session);
        assert_eq!(cpu, gpu);
        assert_eq!(session.memory_work().read, 1);
        assert_eq!(session.memory_work().value, 1);
        assert_eq!(session.memory_fallbacks(), Default::default());
        assert_eq!(
            (session.router_slots_work(), session.router_cycles_work()),
            (1, 1)
        );
    }
}
