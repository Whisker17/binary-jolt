use super::*;

// keep: (b) Persistent joint tick command image survives intervening BITZ_FRONT and later-stage writes on warm replay.
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: requires CUDA device 0")]
fn persistent_command_image_survives_intervening_scratch_writes_on_warm_replay() {
    let b = levels(4, &[2]);
    let plan = JointPlan::lower(
        Chains::new(Some(&b), Some(Shape::new(12, 12).unwrap())),
        &b,
        Front {
            mixed: true,
            registration: true,
        },
        0,
        false,
    )
    .unwrap();
    let total_bytes = plan.arena().total_bytes as usize;
    let mut shape = DeviceShape::new(10, 1, Vec::new());
    let layout = TreeLayout::declare(&mut shape, &b).unwrap();
    let (ticks_plan, ticks_arena) = layout.tick_tables();
    let front_scratch = shape
        .table::<u8>(total_bytes, BITZ_FRONT..=BITZ_FRONT)
        .unwrap();
    let outer_scratch = shape.table::<u8>(total_bytes, OUTER..=OUTER).unwrap();
    let late_scratch = shape.table::<u8>(total_bytes, 10..=10).unwrap();
    #[cfg(not(feature = "cuda"))]
    let ctx = ProofContext::backed(&shape).unwrap();
    #[cfg(feature = "cuda")]
    let ctx = Device::new(0, &shape).unwrap().begin().unwrap();

    let leases = [LeaseRange {
        owner: "t.plan",
        offset: 0,
        bytes: LEASE_LIMIT_BYTES,
    }];
    let key = plan.capture_key(0, 1, [3; 32], [4; 32], HashSuite::Sha3_256, 0, 1, &leases);
    let inv = |gen| JointInvocation {
        proof_generation: gen,
        layout_generation: 1,
        cut_id: 1,
        invocation_id: gen,
        arena_capacity: LEASE_LIMIT_BYTES,
    };
    let mut cache = GraphCache::default();
    let cold_image = plan.encode_plan_image(inv(1));

    let (plan_table, arena_table, reused, cold_tx) = ResidentJointDispatch::stage_arena(
        &ctx,
        ticks_plan,
        ticks_arena,
        &mut cache,
        key.clone(),
        &plan,
        inv(1),
        &leases,
    )
    .unwrap();
    assert!(!reused);
    assert!(plan_table.is_read_only());
    assert_eq!(cold_tx.cold_h2d_bytes, plan.cold_plan_bytes());
    assert_eq!(cold_tx.warm_h2d_bytes, 0);
    let plan_addr = plan_table.lease.address() as u64;
    let arena_addr = arena_table.lease.address() as u64;
    assert!(
        plan_addr + plan.cold_plan_bytes() <= arena_addr
            || arena_addr + plan.arena().total_bytes <= plan_addr
    );
    let (dev_ctx, _) = ResidentJointDispatch::bind_arena(
        &plan_table,
        &arena_table,
        &plan,
        TickContextBinding {
            bitz_point_addr: 16,
            bitz_global_addr: 32,
            bitz_point_len: 2,
            k_y_vars: 1,
            k_rounds: 12,
            active_bitz_layer: 0,
            active_keccak_layer: 11,
        },
    )
    .unwrap();
    assert_eq!(
        dev_ctx.commands,
        plan_addr + size_of::<DeviceHeader>() as u64
    );
    assert_eq!(dev_ctx.header, arena_addr + plan.arena().plan.offset);
    drop((plan_table, arena_table));

    // Overwrite BITZ_FRONT scratch, the ephemeral ticks arena, and later-stage OUTER/OPEN tables.
    let poison = vec![0xA5u8; total_bytes];
    for id in [ticks_arena, front_scratch, outer_scratch, late_scratch] {
        let dirty = DeviceTable::from_host(&ctx, id, &poison).unwrap();
        drop(dirty);
    }

    let (warm_plan, warm_arena, warm_reused, warm_tx) = ResidentJointDispatch::stage_arena(
        &ctx,
        ticks_plan,
        ticks_arena,
        &mut cache,
        key,
        &plan,
        inv(2),
        &leases,
    )
    .unwrap();
    assert!(warm_reused);
    assert_eq!(warm_tx.cold_h2d_bytes, 0);
    assert_eq!(warm_tx.warm_h2d_bytes, 0);
    assert_eq!(warm_plan.lease.address() as u64, plan_addr);
    assert_eq!(warm_plan.to_host().unwrap(), cold_image);
    assert_eq!(warm_arena.to_host().unwrap(), poison);
}

// keep: (c) Resident folded-batch dispatch resolves every standalone and shared BitZ layer setup, round challenge, and finish child write while failing closed on mismatched bindings or multi-round shared Keccak monoliths.
#[test]
fn resident_bitz_batch_resolves_all_layer_rounds_and_finish() {
    let challenges_base = 0x10_0000u64;
    let global_addr = 0x20_0000u64;
    let children_addr = 0x30_0000u64;
    let replies = [0x40_0000u64, 0x41_0000u64];
    let make_batch = |b_levels: &Levels| -> ResidentBitzBatch {
        let batch = Batch::new(b_levels);
        let setup_arg = TreeArgs {
            p: [0; 8],
            n: [0; 8],
            challenge: [0; 2],
            bit_offset: 0,
            rectangles: 0,
            compact: 0,
            operation: TreeOperation::Subsets,
            arity: 4,
        };
        let base_step = TreeStep {
            args: TreeArgs {
                operation: TreeOperation::Round,
                ..setup_arg
            },
            rho: [0; 2],
            equality: 0,
            written: 0,
            dense_shift: 0,
            bind: StepBind::Dense,
            round: StepRound::Dense,
            first_block: 0,
            slot: 0,
            rho_slot: 0,
            coordinate_slot: 0,
        };
        let make_round = |phase, output| BatchRound {
            metadata: 0x50_0000,
            states: 0x51_0000,
            replies: 0,
            slots: children_addr,
            global: global_addr,
            forest_matrices: 0x52_0000,
            matrix: 0x53_0000,
            challenge: 0,
            equality: 0x54_0000,
            output,
            forests: batch.forest_count() as u32,
            active_slots: 0,
            phase,
            endpoint_one: 1,
        };
        let scratch_output_addr = 0x55_0000_u64;
        let layers = batch
            .layers()
            .map(|layer| {
                let round_count = layer.parent_vars();
                let rounds = (0..round_count)
                    .map(|r| {
                        let challenge_offset = r.checked_sub(1).map(|prev| prev as u32);
                        ResidentBitzBatchStep {
                            native: vec![(base_step, challenge_offset)],
                            challenge_offset,
                            replies_slot: r % 2,
                            batch_args: make_round(BatchPhase::Forest, scratch_output_addr),
                        }
                    })
                    .collect::<Vec<_>>();
                let finish_offset = round_count.checked_sub(1).map(|last| last as u32);
                ResidentBitzBatchLayer {
                    setup: vec![setup_arg],
                    rounds,
                    finish: ResidentBitzBatchStep {
                        native: vec![(base_step, finish_offset)],
                        challenge_offset: finish_offset,
                        replies_slot: round_count % 2,
                        batch_args: make_round(BatchPhase::Finish, children_addr),
                    },
                    replies,
                    replies_len: 16,
                }
            })
            .collect();
        ResidentBitzBatch {
            layers,
            metadata_addr: 0x50_0000,
            matrices_addr: 0x52_0000,
            states_addr: 0x51_0000,
            replies_addrs: replies,
        }
    };

    // Standalone multi-layer BitZ exercises every layer setup, round challenge, and Finish child write.
    let multi = levels(6, &[4]);
    let standalone_plan = JointPlan::lower(
        Chains::new(Some(&multi), None),
        &multi,
        Front::default(),
        0,
        false,
    )
    .unwrap();
    let multi_batch = make_batch(&multi);
    let seq = multi_batch
        .plan_command_sequence(
            &standalone_plan,
            challenges_base,
            global_addr,
            children_addr,
        )
        .unwrap();
    let setups = seq.iter().filter(|s| s.kind.is_none()).collect::<Vec<_>>();
    assert_eq!(setups.len(), multi_batch.layers.len());
    assert!(setups
        .iter()
        .enumerate()
        .all(|(idx, s)| s.setup_jobs == 1 && s.layer_idx == idx));
    assert!(seq.windows(2).all(|w| w[0].cmd_index < w[1].cmd_index));
    let finishes = seq
        .iter()
        .filter(|s| s.kind == Some(BitzBatchStepKind::Finish))
        .collect::<Vec<_>>();
    assert_eq!(finishes.len(), multi_batch.layers.len());
    for f in finishes {
        let resolved = f.resolved.as_ref().unwrap();
        assert_eq!(resolved.batch_args.phase, BatchPhase::Finish);
        assert_eq!(resolved.batch_args.output, children_addr);
        assert_eq!(resolved.replies_len, 16);
        assert_eq!(resolved.native.len(), 1);
    }
    for s in seq
        .iter()
        .filter(|s| matches!(s.kind, Some(BitzBatchStepKind::Round(_))))
    {
        let resolved = s.resolved.as_ref().unwrap();
        let BitzBatchStepKind::Round(r) = s.kind.unwrap() else {
            unreachable!();
        };
        assert_eq!(resolved.replies_addr, replies[r % 2]);
        assert_eq!(resolved.clear_addr, replies[1 - (r % 2)]);
        assert_eq!(resolved.batch_args.replies, replies[r % 2]);
        if r == 0 {
            assert_eq!(resolved.batch_args.challenge, 0);
            assert_eq!(resolved.native[0].rho_slot, 0);
        } else {
            assert!(resolved.batch_args.challenge >= challenges_base);
            assert_eq!(resolved.native[0].rho_slot, resolved.batch_args.challenge);
        }
    }

    // Shared 0-round and 1-round BitZ layers execute setup, optional round 0, and Finish cleanly.
    let k_shape = Shape::new(9, 3).unwrap();
    for (b_levels, expected_rounds) in [(levels(2, &[2]), 0usize), (levels(3, &[2]), 1usize)] {
        let shared_plan = JointPlan::lower(
            Chains::new(Some(&b_levels), Some(k_shape)),
            &b_levels,
            Front::default(),
            0,
            false,
        )
        .unwrap();
        let batch = make_batch(&b_levels);
        let shared_seq = batch
            .plan_command_sequence(&shared_plan, challenges_base, global_addr, children_addr)
            .unwrap();
        let round_count = shared_seq
            .iter()
            .filter(|s| matches!(s.kind, Some(BitzBatchStepKind::Round(_))))
            .count();
        let finish_count = shared_seq
            .iter()
            .filter(|s| s.kind == Some(BitzBatchStepKind::Finish))
            .count();
        assert_eq!((round_count, finish_count), (expected_rounds, 1));
    }

    // Shared multi-round BitZ layer under the monolithic Keccak Phase::Rounds fails closed with Order.
    let shared_multi_plan = JointPlan::lower(
        Chains::new(Some(&multi), Some(k_shape)),
        &multi,
        Front::default(),
        0,
        false,
    )
    .unwrap();
    assert_eq!(
        multi_batch
            .plan_command_sequence(
                &shared_multi_plan,
                challenges_base,
                global_addr,
                children_addr,
            )
            .unwrap_err(),
        JointError::Order
    );

    // Mismatched output/global pointers and invalid leases fail closed.
    let mut bad_finish = multi_batch.clone();
    bad_finish.layers[0].finish.batch_args.output = global_addr;
    assert_eq!(
        bad_finish
            .plan_command_sequence(
                &standalone_plan,
                challenges_base,
                global_addr,
                children_addr
            )
            .unwrap_err(),
        JointError::Order
    );
    // Destructive overlap between non-Finish round output and `global[0..6]` fails closed;
    // `output == 0` (`batch_publish_for_ticks`) and `global + 32` (in-place `q1..q4`) pass.
    for destructive in [global_addr, global_addr + 16, global_addr + 48] {
        let mut bad_overlap = multi_batch.clone();
        bad_overlap.layers[0].rounds[0].batch_args.output = destructive;
        assert_eq!(
            bad_overlap
                .plan_command_sequence(
                    &standalone_plan,
                    challenges_base,
                    global_addr,
                    children_addr
                )
                .unwrap_err(),
            JointError::Lease
        );
    }
    for safe_out in [0_u64, global_addr + 32] {
        let mut safe_batch = multi_batch.clone();
        safe_batch.layers[0].rounds[0].batch_args.output = safe_out;
        assert!(safe_batch
            .plan_command_sequence(
                &standalone_plan,
                challenges_base,
                global_addr,
                children_addr
            )
            .is_ok());
    }

    let mut bad_lease = multi_batch;
    bad_lease.metadata_addr = 0;
    assert_eq!(
        bad_lease
            .plan_command_sequence(
                &standalone_plan,
                challenges_base,
                global_addr,
                children_addr
            )
            .unwrap_err(),
        JointError::Lease
    );
}
