use super::*;

struct RecordingBridge {
    calls: usize,
    site_draw_len: usize,
}

impl<T: PreparedTranscript> BigintBridgeProducer<T> for RecordingBridge {
    fn register(
        &mut self,
        generation: u64,
        transcript: &mut T,
        vectors: &mut VectorProver,
    ) -> Result<RegistrationReceipt, JointError> {
        let _ = vectors
            .draw(
                transcript,
                PhaseSite::BigintRegistration,
                self.site_draw_len,
            )
            .map_err(|e| JointError::Producer(e.to_string()))?;
        self.calls += 1;
        Ok(RegistrationReceipt::new(generation))
    }
}

struct ExhaustingGrind {
    fail_on_call: usize,
    calls: usize,
    inner: SpongeGrindProvider,
}

impl<T: PreparedTranscript> GrindProvider<T> for ExhaustingGrind {
    fn grind(&mut self, transcript: &mut T, bits: u32) -> Result<Option<u64>, JointError> {
        if bits == 0 {
            return Ok(None);
        }
        let current = self.calls;
        self.calls += 1;
        if current == self.fail_on_call {
            return Err(JointError::GrindExhausted);
        }
        self.inner.grind(transcript, bits)
    }
}

fn inv_for(proof_generation: u64, layout_generation: u64) -> JointInvocation {
    JointInvocation {
        proof_generation,
        layout_generation,
        cut_id: proof_generation,
        invocation_id: proof_generation,
        arena_capacity: LEASE_LIMIT_BYTES,
    }
}

fn valid_splits(compiled: &CompiledLeaves) -> Result<Vec<F128>, JointError> {
    let mut splits = Vec::with_capacity(compiled.split_count());
    for claim in compiled.claims() {
        let n = claim.pieces().len();
        if n > 1 {
            splits.push(claim.value() + claim.constant());
            splits.extend(std::iter::repeat_n(ZERO, n - 1));
        }
    }
    Ok(splits)
}

fn real_keccak_fixture(
    n_log: usize,
    live: usize,
) -> (Shape, OutputClaim, PermutationStatement, KeccakWitness) {
    let shape = Shape::new(n_log, 12).unwrap();
    let inputs: Vec<[u64; 25]> = (0..live)
        .map(|i| {
            std::array::from_fn(|lane| {
                ((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (lane as u64 + 3))
                    .rotate_left(lane as u32)
            })
        })
        .collect();
    let point = (0..n_log)
        .map(|i| F128::from_raw((0x1234 << 64) | (i as u128 + 7)))
        .collect();
    let output = OutputClaim::of_inputs(shape, &inputs, point).unwrap();
    let statement = PermutationStatement::new(shape, output.clone()).unwrap();
    let witness = KeccakWitness::generate(shape, &inputs).unwrap();
    (shape, output, statement, witness)
}

fn bitz_bits_and_target<'q>(
    fq: &ProofPrime<'q>,
    n: usize,
) -> (Vec<u64>, CoefficientTensor<'q>, Residue<'q>) {
    let factors = (0..n)
        .map(|i| {
            [
                fq.from_u64((i as u64) * 3 + 1),
                fq.from_u64((i as u64) * 5 + 2),
            ]
        })
        .collect();
    let tensor = CoefficientTensor::new(factors);
    let table = tensor.table(fq, 0..n);
    let bits: Vec<u64> = (0..(1usize << n).div_ceil(64))
        .map(|w| 0x5a5a_1234_5678_9abcu64.wrapping_add(w as u64 * 0x1010_0101))
        .collect();
    let mut target = fq.zero();
    for (idx, &coeff) in table.iter().enumerate() {
        if ((bits[idx / 64] >> (idx % 64)) & 1) != 0 {
            target = fq.add(target, coeff);
        }
    }
    (bits, tensor, target)
}

fn empty_vectors(registration: bool, shared: bool) -> VectorProver {
    let sites = registration.then_some(PhaseSite::BigintRegistration);
    let phases = PhaseTable::for_phases(sites.into_iter().map(|site| {
        let mut group = PhaseGroups::new(site);
        group.push(GroupKind::Point { len: 2 }, 0);
        group
    }))
    .unwrap()
    .with_shared_ticks(shared)
    .planned_phases();
    VectorProver::for_statement(phases)
}

// keep: (c) Real BitZ and Keccak producers match the verifier across both suites, suffix directions, normalization, and standalone modes.
#[test]
fn joint_real_producers_verify_across_geometries() {
    let prime = Modulus::new((1u128 << 107) - 1).unwrap();
    let leases = [LeaseRange::new("t.plan", 0, 64 * 1024).unwrap()];
    let cases = [
        (2u8, &[2u8][..], 9usize, 3usize, false, HashSuite::Sha3_256),
        (6, &[4], 9, 5, true, HashSuite::Keccak256),
        (16, &[12, 8, 8, 8, 8], 9, 4, false, HashSuite::Sha3_256),
    ];
    for (idx, &(n_bits, rows, k_log, k_live, registration, suite)) in cases.iter().enumerate() {
        let b_levels = levels(n_bits, rows);
        let (shape, output, statement, k_witness) = real_keccak_fixture(k_log, k_live);
        let chains = Chains::new(Some(&b_levels), Some(shape));
        let front = Front {
            mixed: false,
            registration,
        };
        let plan = JointPlan::lower(chains, &b_levels, front, 0, false).unwrap();
        let key = plan.capture_key(0, 1, [1; 32], [2; 32], suite, 0, 1, &leases);
        prime
            .with_lease(|fq| {
                let (bits, tensor, target) = bitz_bits_and_target(&fq, usize::from(n_bits));
                let input = PublicInput {
                    prime: fq,
                    tensor: &tensor,
                    target,
                    levels: &b_levels,
                };
                let b_witness = BitzWitness::new(&input, &bits).unwrap();
                let r_bases = row_bases(&input).unwrap();
                let mut bitz_prod = RealBitzProducer::new(&input, &b_witness, &r_bases).unwrap();
                let mut driver = JointDriver::new();
                let (mut transcript, mut verify_transcript) = (
                    recorded_fixture(b"t2-real-joint"),
                    recorded_fixture(b"t2-real-joint"),
                );
                let mut vectors = empty_vectors(registration, true);
                let mut bridge = RecordingBridge {
                    calls: 0,
                    site_draw_len: 2,
                };
                let (exec, finished, ram_ok) = with_real_keccak(
                    &statement,
                    &output,
                    &k_witness,
                    chains.ticked_keccak(),
                    [Some(k_live), None],
                    1,
                    KeccakFaults::default(),
                    |keccak_prod| {
                        driver.execute(
                            &plan,
                            key.clone(),
                            inv_for((idx + 1) as u64, 1),
                            &leases,
                            Some(&mut bitz_prod),
                            Some(keccak_prod),
                            &mut bridge,
                            &mut SpongeGrindProvider,
                            &mut transcript,
                            &mut vectors,
                        )
                    },
                )
                .unwrap();
                assert!(ram_ok && exec.final_claims.as_ref().is_some_and(|c| !c.is_empty()));
                assert_eq!(bridge.calls, usize::from(registration));
                assert_eq!(
                    (
                        exec.drain.transfers.warm_h2d_bytes,
                        exec.drain.transfers.intermediate_d2h_bytes,
                        exec.drain.transfers.non_proof_d2h_bytes,
                        exec.drain.transfers.proof_drain_bytes,
                    ),
                    (0, 0, 0, plan.total_tick_and_bitz_drain_bytes())
                );
                let (k_proof, k_claims) = finished.unwrap();
                let (bit_claims, verified_claims) = verify_joint_chains(
                    &input,
                    b_witness.terminal_partials(),
                    chains,
                    &statement,
                    &k_proof,
                    &exec.drain.bitz_bytes,
                    &exec.drain.tick_bytes,
                    &mut verify_transcript,
                )
                .unwrap();
                assert_eq!(verified_claims, k_claims);
                assert_eq!(Some(bit_claims), exec.final_claims);
                if registration {
                    let mut v_vectors = empty_vectors(true, true);
                    let _ = v_vectors
                        .draw(&mut verify_transcript, PhaseSite::BigintRegistration, 2)
                        .unwrap();
                    assert!(v_vectors.finish().is_ok());
                }
                assert!(vectors.finish().is_ok());
                assert_eq!(transcript.state(), verify_transcript.state());
                assert_eq!(
                    transcript.challenge_vector(2).unwrap(),
                    verify_transcript.challenge_vector(2).unwrap()
                );
            })
            .unwrap();
    }

    // Standalone B-only with real verifier normalization (`leaves::combine` -> `bind` -> `normalize_endpoints`).
    prime
        .with_lease(|fq| {
            let mut counts = [0u64; MOpcode::ALL.len()];
            counts[MOpcode::MUL as usize] = 1;
            let int_layout = IntegerLayout::new(&counts).unwrap();
            let n_bits = int_layout.log_bits() as u8;
            let b_levels = levels(n_bits, &[n_bits.min(8)]);
            let (bits, tensor, target) = bitz_bits_and_target(&fq, usize::from(n_bits));
            let input = PublicInput {
                prime: fq,
                tensor: &tensor,
                target,
                levels: &b_levels,
            };
            let b_witness = BitzWitness::new(&input, &bits).unwrap();
            let r_bases = row_bases(&input).unwrap();
            let mut bitz_prod = RealBitzProducer::new(&input, &b_witness, &r_bases)
                .unwrap()
                .with_normalization(&int_layout, valid_splits);
            let chains = Chains::new(Some(&b_levels), None);
            let plan = JointPlan::lower(chains, &b_levels, Front::default(), 0, false).unwrap();
            assert_eq!(plan.launches().pruned_sections, 2);
            let key = plan.capture_key(0, 1, [0; 32], [0; 32], HashSuite::Sha3_256, 0, 1, &leases);
            let mut driver = JointDriver::new();
            let (mut t, mut vt) = (
                recorded_fixture(b"t2-b-only"),
                recorded_fixture(b"t2-b-only"),
            );
            let mut vectors = empty_vectors(false, false);
            let exec = driver
                .execute(
                    &plan,
                    key,
                    inv_for(1, 1),
                    &leases,
                    Some(&mut bitz_prod),
                    None::<&mut dyn KeccakProducer<RecordedTranscript>>,
                    &mut AbsentBridge,
                    &mut SpongeGrindProvider,
                    &mut t,
                    &mut vectors,
                )
                .unwrap();
            assert_eq!(exec.drain.tick_bytes, [0u8; 0]);
            let splits = bitz_prod.normalized_splits().unwrap();
            let claims = verify_standalone_bitz(
                &input,
                b_witness.terminal_partials(),
                &exec.drain.bitz_bytes,
                &mut vt,
            )
            .unwrap();
            assert_eq!(exec.final_claims.unwrap(), claims);
            let combined = combine_leaves(&int_layout, &b_levels, &claims, &mut vt).unwrap();
            let (bound_leaves, _) = combined.bind(splits, &mut vt).unwrap().split_decoder();
            assert!(bound_leaves.normalize_endpoints(Default::default()).is_ok());
            assert_eq!(t.state(), vt.state());
        })
        .unwrap();

    // Standalone K-only, neither chain, capture-key width sensitivity, and cache validation.
    let empty = Levels::absent();
    let none_plan =
        JointPlan::lower(Chains::new(None, None), &empty, Front::default(), 0, false).unwrap();
    assert_eq!(
        (
            none_plan.launches().submissions,
            none_plan.launches().pruned_sections
        ),
        (0, 3)
    );
    let k_front = Front {
        mixed: false,
        registration: true,
    };
    let k_only_9 = JointPlan::lower(
        Chains::new(None, Some(Shape::new(9, 12).unwrap())),
        &empty,
        k_front,
        0,
        false,
    )
    .unwrap();
    let k_only_10 = JointPlan::lower(
        Chains::new(None, Some(Shape::new(10, 12).unwrap())),
        &empty,
        k_front,
        0,
        false,
    )
    .unwrap();
    assert!(!k_only_9.has_bitz() && k_only_9.has_keccak() && !k_only_9.has_shared());
    assert_eq!(k_only_9.launches().pruned_sections, 1);
    let key_9 = k_only_9.capture_key(0, 1, [0; 32], [0; 32], HashSuite::Sha3_256, 0, 1, &leases);
    let key_10 = k_only_10.capture_key(0, 1, [0; 32], [0; 32], HashSuite::Sha3_256, 0, 1, &leases);
    assert_ne!(key_9.keccak_layer_rounds, key_10.keccak_layer_rounds);
    let mut cache = GraphCache::default();
    assert_eq!(
        cache.prepare(key_10, &k_only_9, inv_for(1, 1), &leases),
        Err(JointError::Geometry)
    );
    let alt_leases = [LeaseRange::new("t.plan", 256, 64 * 1024).unwrap()];
    assert_eq!(
        cache.prepare(key_9.clone(), &k_only_9, inv_for(1, 1), &alt_leases),
        Err(JointError::Lease)
    );
    assert!(cache
        .prepare(key_9.clone(), &k_only_9, inv_for(1, 1), &leases)
        .is_ok());
    assert_eq!(
        cache.prepare_with_upload(key_9, &k_only_9, inv_for(2, 1), &leases, |_, _| Ok(16)),
        Err(JointError::Order)
    );
}

// keep: (a) T26 controls, n=32 cut 25694235/7, 1 MiB subranges, pruning, and capacity bounds stay pinned.
#[test]
fn joint_pruning_t26_controls_and_n32_cut_25694235_7() {
    let layout = ScheduleArenaLayout::pack(256, true).unwrap();
    assert!(layout.total_bytes <= LEASE_LIMIT_BYTES && layout.plan.offset == 256);
    assert_eq!(
        (
            layout.control.offset % 256,
            layout.ledger.offset % 256,
            layout.drain.offset % 256
        ),
        (0, 0, 0)
    );
    assert!(layout.diagnostics.unwrap().offset.is_multiple_of(256));
    assert_eq!(
        ScheduleArenaLayout::pack(128, false),
        Err(JointError::Lease)
    );

    let cut = levels(32, &[11; 6]);
    let plan = JointPlan::lower(
        Chains::new(Some(&cut), Some(Shape::new(10, 12).unwrap())),
        &cut,
        Front {
            mixed: false,
            registration: true,
        },
        0,
        false,
    )
    .unwrap();
    assert_eq!(
        (
            plan.max_bitz_rounds(),
            plan.field_count(Writer::Shared),
            plan.nonce_count(Writer::Shared),
            plan.drain_bytes(Writer::Shared),
            plan.launches().submissions,
        ),
        (35, 900, 180, 15_120, 1)
    );
    assert!(plan.cold_plan_bytes() <= 65_536);
    assert_eq!(
        (size_of::<DeviceCommand>(), size_of::<DeviceReceipt>()),
        (64, 32)
    );

    let oversized = levels(34, &[11; 6]);
    assert_eq!(
        JointPlan::lower(
            Chains::new(Some(&oversized), Some(Shape::new(18, 12).unwrap())),
            &oversized,
            Front::default(),
            0,
            false,
        )
        .err(),
        Some(JointError::Capacity)
    );
}

// keep: (d) Nonce boundaries, raw quartic ABI, C++17 host checks, and drain verification fail closed.
#[test]
fn joint_nonce_boundaries_and_drain_rejection() {
    let b = levels(3, &[2]);
    let plan =
        JointPlan::lower(Chains::new(Some(&b), None), &b, Front::default(), 0, false).unwrap();
    assert_eq!(plan.nonce_bits(Writer::Bitz), [2, 1]);
    let mut drain = ResidentDrain::new(&plan, 7);
    for (idx, cmd) in plan.commands().iter().enumerate() {
        let dcmd = &plan.device_commands()[idx];
        assert_eq!(
            host_ffi::expected_receipt(dcmd),
            (dcmd.expected_receipt_layer(), dcmd.expected_receipt_round())
        );
        let fields = vec![F128::from_raw(idx as u128 + 1); cmd.fields.len()];
        if !fields.is_empty() {
            drain
                .write_fields(cmd.writer, cmd.fields.start, &fields)
                .unwrap();
        }
        if !cmd.nonces.is_empty() {
            let bits = match cmd.op {
                Op::Round(r) => r.bits,
                Op::Selector { bits } => bits,
                _ => 0,
            };
            let max_valid = GrindBits::new(bits).unwrap().nonce_bound() - 1;
            drain
                .write_nonce(cmd.writer, cmd.nonces.start, bits, Some(max_valid))
                .unwrap();
        }
        drain.challenge_cursor = cmd.challenges.end;
        drain.vector_cursor = cmd.vectors.end;
        drain
            .record_receipt(
                idx,
                dcmd.op,
                dcmd.expected_receipt_layer(),
                dcmd.expected_receipt_round(),
            )
            .unwrap();
    }
    let encoded = drain_and_encode(&plan, &drain, 7, false, Default::default()).unwrap();
    assert_eq!(
        encoded.transfers.proof_drain_bytes,
        plan.total_tick_and_bitz_drain_bytes()
    );

    let round_idx = plan
        .device_commands()
        .iter()
        .position(|c| c.op == OP_ROUND)
        .unwrap();
    let mut bad = drain.clone();
    bad.ledger[round_idx].layer ^= 1;
    assert_eq!(
        drain_and_encode(&plan, &bad, 7, false, Default::default()),
        Err(JointError::Order)
    );
    bad.ledger[round_idx].layer ^= 1;
    bad.ledger[round_idx].round += 1;
    assert_eq!(
        drain_and_encode(&plan, &bad, 7, false, Default::default()),
        Err(JointError::Order)
    );

    let valid_round = DeviceCommand {
        op: OP_ROUND,
        bitz_layer: 0,
        keccak_layer: 10,
        writer: 1,
        step_bits: 0,
        arg0: 0,
        arg1: 5,
        bits: 3,
        fields_start: 0,
        fields_len: 5,
        nonces_start: 0,
        nonces_len: 1,
        challenges_start: 0,
        challenges_len: 1,
        vectors_start: 0,
        vectors_len: 0,
        reserved: [0; 3],
    };
    let mut st = TICK_OK;
    assert!(host_ffi::validate_round(&valid_round, 8, 4, 4, &mut st) && st == TICK_OK);
    let mut wrapped = valid_round;
    wrapped.fields_start = u32::MAX - 2;
    assert!(!host_ffi::validate_round(&wrapped, 8, 4, 4, &mut st) && st == TICK_ERR_BOUNDS);
    let mut bad_wire = valid_round;
    bad_wire.fields_len = 6;
    st = TICK_OK;
    assert!(!host_ffi::validate_round(&bad_wire, 16, 4, 4, &mut st) && st == TICK_ERR_POLY);
    let mut ledger = [DeviceReceipt::default(); 2];
    let (mut receipts, mut cmd_cursor, mut st) = (0u32, 0u32, TICK_OK);
    assert!(host_ffi::record_receipt(
        &mut ledger,
        7,
        0,
        &valid_round,
        &mut receipts,
        &mut cmd_cursor,
        &mut st
    ));
    assert_eq!((receipts, cmd_cursor, st), (1, 1, TICK_OK));
    assert!(!host_ffi::record_receipt(
        &mut ledger,
        7,
        0,
        &valid_round,
        &mut receipts,
        &mut cmd_cursor,
        &mut st
    ));
    assert_eq!((receipts, cmd_cursor, st), (1, 1, TICK_ERR_ORDER));

    let joint_plan = JointPlan::lower(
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
    let hdr = joint_plan.header(JointInvocation {
        proof_generation: 7,
        layout_generation: 1,
        cut_id: 1,
        invocation_id: 7,
        arena_capacity: LEASE_LIMIT_BYTES,
    });
    let mut counts = DeviceCursorCounts::default();
    let mut cur_st = TICK_OK;
    let mut bitz_fields_out = vec![F128::default(); joint_plan.field_count(Writer::Bitz) as usize];
    let mut bitz_nonces_out = vec![0u32; joint_plan.nonce_count(Writer::Bitz) as usize];
    let mut challenges_out = vec![F128::default(); joint_plan.challenge_count() as usize];
    for (idx, dcmd) in joint_plan.device_commands().iter().enumerate() {
        let ok = match dcmd.op {
            OP_ROOTS | OP_CHILDREN | OP_LEAVES => {
                let vals: Vec<F128> = (0..dcmd.fields_len)
                    .map(|j| F128::from_raw(((idx as u128 + 1) << 16) | u128::from(j + 1)))
                    .collect();
                host_ffi::write_bitz_fields(
                    dcmd,
                    &hdr,
                    &vals,
                    &mut bitz_fields_out,
                    &mut counts,
                    &mut cur_st,
                )
            }
            OP_COLUMNS | OP_SLOTS | OP_SELECTOR => {
                let chs: Vec<F128> = (0..dcmd.challenges_len)
                    .map(|j| F128::from_raw(((idx as u128 + 3) << 16) | u128::from(j + 1)))
                    .collect();
                host_ffi::write_bitz_draw(
                    dcmd,
                    &hdr,
                    u64::from(dcmd.nonces_start + 5),
                    &chs,
                    &mut bitz_nonces_out,
                    &mut challenges_out,
                    &mut counts,
                    &mut cur_st,
                )
            }
            _ => host_ffi::advance_cursors(dcmd, &hdr, &mut counts, &mut cur_st),
        };
        assert!(ok, "op {} failed with {cur_st:#x}", dcmd.op);
    }
    assert_eq!(cur_st, TICK_OK);
    assert!(bitz_fields_out.iter().all(|v| *v != F128::default()));
    assert!(bitz_nonces_out.iter().all(|&n| n >= 5));
    let kids = [11, 13, 17, 19].map(F128::from_raw);
    let sel = [23, 29].map(F128::from_raw);
    assert_eq!(
        host_ffi::combine_children(&kids, &sel),
        combine_children(&kids, &sel)
    );
    let eq_wire = [31, 37, 41, 43].map(F128::from_raw);
    let (eq_claim, eq_tau, eq_rho) = (F128::from_raw(47), F128::from_raw(53), F128::from_raw(59));
    assert_eq!(
        host_ffi::eval_eq_factored(&eq_wire, eq_claim, eq_tau, eq_rho),
        eval_round_wire(
            WireFormat::EqFactored { tau: eq_tau },
            &eq_wire,
            eq_claim,
            eq_rho
        )
    );
    assert_eq!(
        (
            counts.bitz_fields,
            counts.bitz_nonces,
            counts.shared_fields,
            counts.shared_nonces,
            counts.challenges,
            counts.vectors,
        ),
        (
            joint_plan.field_count(Writer::Bitz),
            joint_plan.nonce_count(Writer::Bitz),
            joint_plan.field_count(Writer::Shared),
            joint_plan.nonce_count(Writer::Shared),
            joint_plan.challenge_count(),
            joint_plan.vector_count(),
        )
    );
    assert!(counts.vectors >= 2 && counts.bitz_fields > 0 && counts.shared_fields > 0);
    assert!(!host_ffi::advance_cursors(
        &valid_round,
        &hdr,
        &mut counts,
        &mut cur_st
    ));
    assert_eq!(cur_st, TICK_ERR_ORDER);

    // Short slices passed into host_ffi wrappers must fail cleanly with TICK_ERR_BOUNDS.
    let children_cmd = joint_plan
        .device_commands()
        .iter()
        .find(|c| c.op == OP_CHILDREN)
        .unwrap();
    let mut short_st = TICK_OK;
    let mut short_counts = DeviceCursorCounts::default();
    assert!(!host_ffi::write_bitz_fields(
        children_cmd,
        &hdr,
        &[ONE; 2],
        &mut bitz_fields_out,
        &mut short_counts,
        &mut short_st,
    ));
    assert_eq!(short_st, TICK_ERR_BOUNDS);
    short_st = TICK_OK;
    let mut short_out = vec![ZERO; 1];
    assert!(!host_ffi::write_bitz_fields(
        children_cmd,
        &hdr,
        &[ONE; 4],
        &mut short_out,
        &mut short_counts,
        &mut short_st,
    ));
    assert_eq!(short_st, TICK_ERR_BOUNDS);
    let sel_cmd = joint_plan
        .device_commands()
        .iter()
        .find(|c| c.op == OP_SELECTOR)
        .unwrap();
    short_st = TICK_OK;
    assert!(!host_ffi::write_bitz_draw(
        sel_cmd,
        &hdr,
        0,
        &[ONE; 1],
        &mut bitz_nonces_out,
        &mut challenges_out,
        &mut short_counts,
        &mut short_st,
    ));
    assert_eq!(short_st, TICK_ERR_BOUNDS);
    short_st = TICK_OK;
    let mut empty_nonces = Vec::new();
    assert!(!host_ffi::write_bitz_draw(
        sel_cmd,
        &hdr,
        0,
        &[ONE; 2],
        &mut empty_nonces,
        &mut challenges_out,
        &mut short_counts,
        &mut short_st,
    ));
    assert_eq!(short_st, TICK_ERR_BOUNDS);

    drain.bitz_nonces[1] = GrindBits::new(1).unwrap().nonce_bound() as u32;
    assert_eq!(
        drain_and_encode(&plan, &drain, 7, false, Default::default()),
        Err(JointError::Difficulty)
    );
    assert_eq!(
        drain_and_encode(&plan, &drain, 8, false, Default::default()),
        Err(JointError::Generation)
    );

    let (tau, claim) = (F128::from_raw(13), F128::from_raw(0x1122));
    let evals = [3, 5, 7, 9].map(F128::from_raw);
    let poly = interpolate_raw_quartic(4, tau, claim, &evals).unwrap();
    let mut global = [ZERO; GLOBAL_STATE_FIELDS];
    global[0] = claim;
    global[1..6].copy_from_slice(&poly);
    assert_eq!(raw_quartic(&global), poly);
    assert_eq!(
        (ONE + tau) * eval_raw_quartic(&poly, ZERO) + tau * eval_raw_quartic(&poly, ONE),
        claim
    );
    for (x, y) in [
        ZERO,
        F128::from_raw(2),
        F128::from_raw(3),
        F128::from_raw(4),
    ]
    .into_iter()
    .zip(evals)
    {
        assert_eq!(eval_raw_quartic(&poly, x), y);
    }
}

// keep: (e) Tampering, grind exhaustion, stale leases, warm reuse with poisoned scratch, and layout invalidation.
#[test]
fn joint_tampering_error_latch_and_reuse_invalidation() {
    let prime = Modulus::new((1u128 << 118) - 5).unwrap();
    let b_levels = levels(6, &[4]);
    let (shape, output, statement, k_witness) = real_keccak_fixture(9, 4);
    let chains = Chains::new(Some(&b_levels), Some(shape));
    let plan = JointPlan::lower(chains, &b_levels, Front::default(), 0, false).unwrap();
    let leases = [LeaseRange::new("t.plan", 0, 64 * 1024).unwrap()];

    let mut latch = ErrorLatch::new();
    latch.latch(TICK_ERR_CLAIM);
    latch.latch(TICK_ERR_GRIND);
    assert_eq!(latch.code(), TICK_ERR_CLAIM);

    let overlapping = [
        LeaseRange::new("a", 0, 512).unwrap(),
        LeaseRange::new("b", 256, 512).unwrap(),
    ];
    assert_eq!(
        inv_for(1, 1).validate(1, &overlapping),
        Err(JointError::Lease)
    );
    assert_eq!(
        inv_for(1, 1).validate(2, &leases),
        Err(JointError::Generation)
    );

    prime
        .with_lease(|fq| {
            let (bits, tensor, target) = bitz_bits_and_target(&fq, 6);
            let input = PublicInput {
                prime: fq,
                tensor: &tensor,
                target,
                levels: &b_levels,
            };
            let b_witness = BitzWitness::new(&input, &bits).unwrap();
            let r_bases = row_bases(&input).unwrap();

            let mut driver = JointDriver::new();
            let mut prev_bytes = None;
            for gen in 1u64..=4 {
                let layout_gen = if gen == 4 { 2 } else { 1 };
                let key = plan.capture_key(
                    0,
                    1,
                    [7; 32],
                    [8; 32],
                    HashSuite::Sha3_256,
                    0,
                    layout_gen,
                    &leases,
                );
                if gen > 1 {
                    driver.poison_scratch();
                }
                let mut bitz_prod = RealBitzProducer::new(&input, &b_witness, &r_bases).unwrap();
                let mut t = recorded_fixture(b"t2-reuse");
                let mut vectors = empty_vectors(false, true);
                let (exec, _, _) = with_real_keccak(
                    &statement,
                    &output,
                    &k_witness,
                    chains.ticked_keccak(),
                    [Some(4), None],
                    1,
                    KeccakFaults::default(),
                    |k| {
                        driver.execute(
                            &plan,
                            key.clone(),
                            inv_for(gen, layout_gen),
                            &leases,
                            Some(&mut bitz_prod),
                            Some(k),
                            &mut AbsentBridge,
                            &mut SpongeGrindProvider,
                            &mut t,
                            &mut vectors,
                        )
                    },
                )
                .unwrap();
                assert_eq!(exec.reused_graph, matches!(gen, 2 | 3));
                assert_eq!(exec.drain.transfers.warm_h2d_bytes, 0);
                assert_eq!(
                    exec.drain.transfers.cold_h2d_bytes,
                    if exec.reused_graph {
                        0
                    } else {
                        plan.cold_plan_bytes()
                    }
                );
                let pair = (exec.drain.bitz_bytes, exec.drain.tick_bytes);
                if let Some(ref prev) = prev_bytes {
                    assert_eq!(&pair, prev);
                } else {
                    prev_bytes = Some(pair);
                }
            }
            assert_eq!((driver.cache().captures(), driver.cache().reuses()), (2, 2));

            let stale_key =
                plan.capture_key(0, 1, [7; 32], [8; 32], HashSuite::Sha3_256, 0, 2, &leases);
            let mut bitz_prod = RealBitzProducer::new(&input, &b_witness, &r_bases).unwrap();
            let mut t = recorded_fixture(b"t2-stale");
            let mut vectors = empty_vectors(false, true);
            let stale_err = with_real_keccak(
                &statement,
                &output,
                &k_witness,
                chains.ticked_keccak(),
                [Some(4), None],
                1,
                KeccakFaults::default(),
                |k| {
                    driver.execute(
                        &plan,
                        stale_key.clone(),
                        inv_for(4, 2),
                        &leases,
                        Some(&mut bitz_prod),
                        Some(k),
                        &mut AbsentBridge,
                        &mut SpongeGrindProvider,
                        &mut t,
                        &mut vectors,
                    )
                },
            );
            assert_eq!(stale_err.unwrap_err(), JointError::Generation);

            let faults = [
                (true, KeccakFaults::default(), None, JointError::Claim),
                (
                    false,
                    KeccakFaults {
                        tamper_product_layer: Some(10),
                        tamper_terminal_layer: None,
                    },
                    None,
                    JointError::Claim,
                ),
                (
                    false,
                    KeccakFaults {
                        tamper_product_layer: None,
                        tamper_terminal_layer: Some(10),
                    },
                    None,
                    JointError::Claim,
                ),
                (
                    false,
                    KeccakFaults::default(),
                    Some(2),
                    JointError::GrindExhausted,
                ),
            ];
            for (idx, &(tamper_child, k_fault, fail_grind, ref expected)) in
                faults.iter().enumerate()
            {
                let mut d = JointDriver::new();
                let key =
                    plan.capture_key(0, 1, [9; 32], [9; 32], HashSuite::Sha3_256, 0, 1, &leases);
                let mut bitz_prod = RealBitzProducer::new(&input, &b_witness, &r_bases).unwrap();
                if tamper_child {
                    bitz_prod.tamper_child_on(0);
                }
                let mut t = recorded_fixture(b"t2-fault");
                let mut vectors = empty_vectors(false, true);
                let mut grind = ExhaustingGrind {
                    fail_on_call: fail_grind.unwrap_or(usize::MAX),
                    calls: 0,
                    inner: SpongeGrindProvider,
                };
                let err = with_real_keccak(
                    &statement,
                    &output,
                    &k_witness,
                    chains.ticked_keccak(),
                    [Some(4), None],
                    1,
                    k_fault,
                    |k| {
                        d.execute(
                            &plan,
                            key.clone(),
                            inv_for((idx + 1) as u64, 1),
                            &leases,
                            Some(&mut bitz_prod),
                            Some(k),
                            &mut AbsentBridge,
                            &mut grind,
                            &mut t,
                            &mut vectors,
                        )
                    },
                )
                .unwrap_err();
                assert_eq!(&err, expected);
            }
        })
        .unwrap();
}
