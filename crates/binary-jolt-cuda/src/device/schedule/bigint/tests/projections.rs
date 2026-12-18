use super::*;

// keep: (c) C++17 device kernels, ResidentBridge, BigintRecordProjectionPlan (multi+singleton), and unified PortProjectionPlan match CPU oracles
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: requires CUDA GPU")]
fn device_prefix_cycle_ram_record_and_port_projections_match_cpu() {
    let mul = BigintFlavour::from_index(0).expect("mul");
    let inv = BigintFlavour::from_index(1).expect("inv");
    let (statement, pp, witness, header) = ported_checked(&[(mul, 2), (inv, 1)]);
    let checked = build_checked(&statement, &pp, &witness, header);
    let placement = checked.families().bigint_placement().expect("placement");
    let plan = checked.port_plan();

    let log_t = 6u32;
    let addr_bits = 8u32;
    let id = identity(log_t, addr_bits);
    let invocation = 1u64;
    let mul_class = &placement.classes()[0];
    let inv_class = &placement.classes()[1];

    // Build prefix packet from verifier's PortPrefix for both MULMOD (slot 0) and INVMOD (slot 1).
    let r_bit = [f(3), f(5), f(7), f(11), f(13), f(17)];
    let mut pre = OffsetGather::new(SourceId::RamPre);
    let mut post = OffsetGather::new(SourceId::RamPost);
    let w_mul = Omega::tensors(vec![
        OmegaTensor::word_window(0, vec![f(19)], &r_bit).expect("w")
    ])
    .expect("omega");
    let w_inv = Omega::tensors(vec![OmegaTensor::word_window(0, vec![], &r_bit).expect("w")])
        .expect("omega");
    for off in 0..8 {
        pre.add_port_weight(PortProvider::Bigint(0), off, f(23 + off as u128), &w_mul)
            .expect("pre mul");
    }
    for off in 8..12 {
        post.add_port_weight(PortProvider::Bigint(0), off, f(41 + off as u128), &w_mul)
            .expect("post mul");
    }
    for off in 0..4 {
        pre.add_port_weight(PortProvider::Bigint(1), off, f(61 + off as u128), &w_inv)
            .expect("pre inv");
    }
    for off in 4..8 {
        post.add_port_weight(PortProvider::Bigint(1), off, f(71 + off as u128), &w_inv)
            .expect("post inv");
    }
    let geoms = [
        PortGeometry {
            provider: PortProvider::Bigint(0),
            ports: 3,
            words: 4,
            lane_bits: 2,
            records: 1,
        },
        PortGeometry {
            provider: PortProvider::Bigint(1),
            ports: 2,
            words: 4,
            lane_bits: 2,
            records: 0,
        },
    ];
    let port_prefix = PortPrefix::new(
        geoms.into_iter(),
        [(&pre, f(2)), (&post, f(9))],
        &r_bit,
        &[f(0), f(0)],
    )
    .expect("prefix")
    .expect("some prefix");
    let packet = Prefix::new(plan, &port_prefix).expect("compact prefix");

    // Prepare real reductions for MULMOD (rounds=1) and INVMOD (singleton, rounds=0).
    let mut t_prep = fresh_transcript(31);
    let mut v_prep = reg_vectors(placement);
    let reg = RegisteredBigint::register(
        placement,
        &sample_native_endpoints(placement),
        (&mut t_prep, &mut v_prep),
    )
    .expect("reg");
    let mut run = ResidentBridgeRun::new(
        reg,
        vec![
            PortedProvider {
                provider: PortProvider::Bigint(0),
                words: 4,
                log_records: 1,
                live: 2,
            },
            PortedProvider {
                provider: PortProvider::Bigint(1),
                words: 4,
                log_records: 0,
                live: 1,
            },
        ],
    );
    let prefix_members = run.prefix_members().expect("resident prefix members");
    assert_eq!(prefix_members.len(), run.registered().gathers().len());
    assert!(prefix_members.iter().all(|m| m.exits()));
    let alphas = vec![f(2); run.registered().gathers().len()];
    run.finish_prefix(&r_bit, &alphas, f(77), vec![f(10), f(11), f(12)], f(88))
        .expect("finish prefix");
    let cycle_member = run
        .cycle_member(checked.families())
        .expect("resident cycle member");
    assert_eq!(cycle_member.num_rounds(), log_t as usize);
    let mem_read = run.memory().expect("memory").expect("some memory");
    let target = run.memory_target().expect("target").expect("ported");
    assert_eq!(target.target, mem_read.target);
    assert_eq!(target.fold, mem_read.fold);
    assert_eq!(target.words.len(), 0);
    let expected_words = memory_words(
        alphas.iter().copied().zip(run.registered().gathers()),
        &[
            PortedProvider {
                provider: PortProvider::Bigint(0),
                words: 4,
                log_records: 1,
                live: 2,
            },
            PortedProvider {
                provider: PortProvider::Bigint(1),
                words: 4,
                log_records: 0,
                live: 1,
            },
        ],
        &r_bit,
    )
    .expect("expected words");
    assert_ne!(mem_read.words.len(), 0);
    assert_eq!(mem_read.words, expected_words);

    let r_3 = [f(31), f(37), f(41), f(43), f(47), f(53)];
    let cycle_vals_prep = BigintCycleValues {
        pushed: vec![F128::zero(); 4],
        inc: Some(F128::zero()),
        lane: F128::zero(),
        owned_tag: Some(F128::zero()),
        coverage: vec![f(1), f(1)],
    };
    let mut v_rec = VectorProver::for_statement(
        PhaseTable::for_phases([record_phase(placement).expect("phase")])
            .expect("pt")
            .planned_phases(),
    );
    let mut finished = Box::new(run)
        .prepare_records(
            checked.families(),
            cycle_vals_prep.clone(),
            &r_3,
            &mut t_prep,
            &mut v_rec,
        )
        .expect("prepare records");
    assert_eq!(finished.record_members.len(), finished.reductions.len());
    let mut reds = finished.reductions.drain(..);
    let mul_red = reds.next().expect("mul red");
    let inv_red = reds.next().expect("inv red");

    let mut shape = Shape::new(log_t, 12, Vec::new());
    let id_mul_h = shape.table::<u32>(8, 0..=10).expect("mul h");
    let id_mul_old = shape.table::<u64>(24, 0..=10).expect("mul old");
    let id_mul_del = shape.table::<u64>(8, 0..=10).expect("mul del");
    let id_inv_h = shape.table::<u32>(4, 0..=10).expect("inv h");
    let id_inv_old = shape.table::<u64>(8, 0..=10).expect("inv old");
    let id_inv_del = shape.table::<u64>(4, 0..=10).expect("inv del");
    let id_fault = shape.table::<u32>(2, 0..=10).expect("fault");
    let id_rbit = shape.table::<F128>(6, 0..=10).expect("rbit");
    let id_r3 = shape.table::<F128>(log_t as usize, 0..=10).expect("r3");
    let id_r4 = shape.table::<F128>(log_t as usize, 0..=10).expect("r4");
    let id_r5 = shape.table::<F128>(log_t as usize, 0..=10).expect("r5");
    let id_aram = shape
        .table::<F128>(addr_bits as usize, 0..=10)
        .expect("aram");
    let id_rlink = shape.table::<F128>(1, 0..=10).expect("rlink");
    let id_alpha3 = shape.table::<F128>(3, 0..=10).expect("a3");
    let id_alpha2 = shape.table::<F128>(2, 0..=10).expect("a2");
    let id_pref = shape
        .table::<F128>(packet.field_count(), 0..=10)
        .expect("pref");
    let id_out2 = shape.table::<F128>(2, 0..=10).expect("out2");
    let id_out4 = shape.table::<F128>(4, 0..=10).expect("out4");
    let id_zlink_eq = shape.table::<F128>(4, 0..=10).expect("zlink eq");
    let id_zlink_part = shape.table::<F128>(4, 0..=10).expect("zlink part");
    let id_zlink_out = shape.table::<F128>(1, 0..=10).expect("zlink out");
    // Resident committed bit-table covering every pointer block rect.
    let committed_rows = 64usize;
    let id_committed = shape
        .table::<F128>(committed_rows * 2, 0..=10)
        .expect("committed");
    let id_ind_blks = shape.table::<F128>(16, 0..=10).expect("ind blks");
    let id_ind_out = shape
        .table::<F128>(
            mul_red
                .pointer()
                .pointer()
                .committed_bits()
                .max(inv_red.pointer().pointer().committed_bits())
                .max(1),
            0..=10,
        )
        .expect("ind out");
    let id_rec_coeff = shape.table::<F128>(1, 0..=10).expect("rec coeff");
    let id_rec_round_out = shape
        .table::<F128>(mul_red.degrees().first().copied().unwrap_or(0) + 1, 0..=10)
        .expect("rec round out");
    let link_scratch = ClassLinkScratchLayout::declare(&mut shape, 1, 3, 11).expect("link scr");

    let mul_rec_group = Group {
        family: Family::BigintRecord { class: 0 },
        degrees: vec![mul_red.degrees().to_vec()],
        sender: 0,
        fields: BigintRecordReduction::planned_read_count(mul_class),
    };
    let inv_rec_group = Group {
        family: Family::BigintRecord { class: 1 },
        degrees: vec![inv_red.degrees().to_vec()],
        sender: 0,
        fields: BigintRecordReduction::planned_read_count(inv_class),
    };
    let mul_rec_plan =
        BigintRecordProjectionPlan::declare(&mut shape, &mul_rec_group, 0, mul_class)
            .expect("mul rec plan");
    let inv_rec_plan =
        BigintRecordProjectionPlan::declare(&mut shape, &inv_rec_group, 0, inv_class)
            .expect("inv rec plan");

    let pf = checked.port_families();
    let mul_geom: &ReducePortGeometry = &pf.families()[0];
    let inv_geom: &ReducePortGeometry = &pf.families()[1];
    let rels = expected_bigint_port_relations(mul_geom, true).expect("rels");
    assert_eq!(rels.len(), mul_geom.family.members().len() + 2);

    let ctx = test_context(&shape);

    // MULMOD record 0 aliases reader port 0 and writer port 2 (both base = 16): pre-call old
    // words at identical addresses MUST agree (`mul_old[8..12] == mul_old[0..4]`).
    let mul_headers = [
        5u32, 16, 24, 16, // record 0: base0 == base2
        19u32, 32, 40, 48, // record 1: disjoint
    ];
    let mut mul_old: [u64; 24] =
        std::array::from_fn(|i| 0x1000_0001u64.wrapping_mul((i + 1) as u64));
    for l in 0..4 {
        mul_old[8 + l] = mul_old[l];
    }
    let mul_deltas: [u64; 8] = std::array::from_fn(|i| 0x0f0f_00f0u64 ^ ((i as u64 + 3) << 17));
    // INVMOD singleton aliases reader port 0 and writer port 1 (both base = 64): `inv_old[4..8] == inv_old[0..4]`.
    let inv_headers = [0x1bu32 | (1u32 << 26), 64, 64, 0];
    let mut inv_old: [u64; 8] = std::array::from_fn(|i| 0x5555_1234u64.wrapping_add(i as u64 * 97));
    for l in 0..4 {
        inv_old[4 + l] = inv_old[l];
    }
    let inv_deltas: [u64; 4] = [0x11, 0x2200, 0x3300_0000, 0x4400_0000_0000];

    let fault = DeviceTable::from_host(&ctx, id_fault, &[0u32, 0]).expect("fault");
    let mul_view = ResidentBigintPortView::from_history(
        id,
        invocation,
        mul_class,
        FamilyHistory::Bigint {
            headers: DeviceTable::from_host(&ctx, id_mul_h, &mul_headers).expect("h"),
            old: DeviceTable::from_host(&ctx, id_mul_old, &mul_old).expect("o"),
            deltas: DeviceTable::from_host(&ctx, id_mul_del, &mul_deltas).expect("d"),
        },
        fault.clone(),
    )
    .expect("mul view")
    .with_handles(PortScheduleHandlesInput::default())
    .expect("handles");
    let inv_view = ResidentBigintPortView::from_history(
        id,
        invocation,
        inv_class,
        FamilyHistory::Bigint {
            headers: DeviceTable::from_host(&ctx, id_inv_h, &inv_headers).expect("h"),
            old: DeviceTable::from_host(&ctx, id_inv_old, &inv_old).expect("o"),
            deltas: DeviceTable::from_host(&ctx, id_inv_del, &inv_deltas).expect("d"),
        },
        fault.clone(),
    )
    .expect("inv view");

    let pref_tbl = DeviceTable::from_host(&ctx, id_pref, packet.fields()).expect("pref");
    let rbit_tbl = DeviceTable::from_host(&ctx, id_rbit, &r_bit).expect("rbit");
    let r_4 = [f(59), f(61), f(67), f(71), f(73), f(79)];
    let r_5 = [f(83), f(89), f(97), f(101), f(103), f(107)];
    let a_ram = [
        f(109),
        f(113),
        f(127),
        f(131),
        f(137),
        f(139),
        f(149),
        f(151),
    ];
    let r_link_mul = [f(157)];
    let alphas_mul = [f(163), f(167), f(173)];
    let alphas_inv = [f(179), f(181)];
    let _ = id_r3;
    let r4_tbl = DeviceTable::from_host(&ctx, id_r4, &r_4).expect("r4");
    let r5_tbl = DeviceTable::from_host(&ctx, id_r5, &r_5).expect("r5");
    let aram_tbl = DeviceTable::from_host(&ctx, id_aram, &a_ram).expect("aram");
    let rlink_tbl = DeviceTable::from_host(&ctx, id_rlink, &r_link_mul).expect("rlink");
    let a3_tbl = DeviceTable::from_host(&ctx, id_alpha3, &alphas_mul).expect("a3");
    let a2_tbl = DeviceTable::from_host(&ctx, id_alpha2, &alphas_inv).expect("a2");

    let lift = WordLift::new(&r_bit).expect("lift");
    let mul_pref = eval_class_prefix(
        &ctx, id, invocation, &mul_view, &pref_tbl, 0, &rbit_tbl, id_out2,
    )
    .expect("mul pref");
    let inv_pref = eval_class_prefix(
        &ctx, id, invocation, &inv_view, &pref_tbl, 1, &rbit_tbl, id_out2,
    )
    .expect("inv pref");

    // Independent CPU reference for prefix sums (with consistent aliased pre-call old words).
    let mul_weights = port_prefix.weights(mul_view.family_id()).expect("mul w");
    let mut cpu_mul_mem = F128::zero();
    let mut cpu_mul_delta = F128::zero();
    for g in 0..2usize {
        for p in 0..3usize {
            for l in 0..4usize {
                let pt = [f((l & 1) as u128), f(((l >> 1) & 1) as u128), f(g as u128)];
                let w_in = mul_weights.evaluate(p, PortView::In, &pt).expect("eval");
                cpu_mul_mem += w_in * lift.evaluate(mul_old[g * 12 + p * 4 + l]);
            }
        }
        for l in 0..4usize {
            let pt = [f((l & 1) as u128), f(((l >> 1) & 1) as u128), f(g as u128)];
            let w_out = mul_weights.evaluate(2, PortView::Out, &pt).expect("eval");
            cpu_mul_delta += w_out * lift.evaluate(mul_deltas[g * 4 + l]);
        }
    }
    assert_eq!(mul_pref.c_mem, cpu_mul_mem);
    assert_eq!(mul_pref.c_delta, cpu_mul_delta);
    assert!(assemble_port_exit(
        placement,
        mul_pref.c_mem + inv_pref.c_mem,
        &[mul_pref.c_delta, inv_pref.c_delta],
        &[]
    )
    .is_ok());

    // ClassLink target parity (multi-record MULMOD + singleton INVMOD).
    let mul_zlink = eval_class_link_target(
        &ctx,
        id,
        invocation,
        &mul_view,
        &rbit_tbl,
        Some(&rlink_tbl),
        &a3_tbl,
        id_zlink_eq,
        id_zlink_part,
        id_zlink_out,
    )
    .expect("mul zlink");
    let inv_zlink = eval_class_link_target(
        &ctx,
        id,
        invocation,
        &inv_view,
        &rbit_tbl,
        None,
        &a2_tbl,
        id_zlink_eq,
        id_zlink_part,
        id_zlink_out,
    )
    .expect("inv zlink");
    assert_eq!(
        mul_zlink,
        eq_index(&r_link_mul, 0).expect("eq")
            * (alphas_mul[0] * lift.evaluate(RAM_START_ADDRESS + 8 * 16)
                + alphas_mul[1] * lift.evaluate(RAM_START_ADDRESS + 8 * 24)
                + alphas_mul[2] * lift.evaluate(RAM_START_ADDRESS + 8 * 16))
            + eq_index(&r_link_mul, 1).expect("eq")
                * (alphas_mul[0] * lift.evaluate(RAM_START_ADDRESS + 8 * 32)
                    + alphas_mul[1] * lift.evaluate(RAM_START_ADDRESS + 8 * 40)
                    + alphas_mul[2] * lift.evaluate(RAM_START_ADDRESS + 8 * 48))
    );
    assert_eq!(
        inv_zlink,
        alphas_inv[0] * lift.evaluate(RAM_START_ADDRESS + 8 * 64)
            + alphas_inv[1] * lift.evaluate(RAM_START_ADDRESS + 8 * 64)
    );

    // 18-field multi-class link check through verifier's ClassLinkClaims.
    let mut total_link_fields = 0;
    for (flavour, rec_bits) in [(0u8, 1usize), (2, 1), (1, 0), (3, 0)] {
        let link = ClassLink::new(BigintFlavour::from_index(flavour).expect("fl"), rec_bits)
            .expect("link");
        let draw = ClassLinkDraw {
            r_link: vec![f(5); rec_bits],
            registers: vec![f(7); link.registers.len()],
            inc: f(11),
        };
        let cells = PortCells {
            inc_link: f(17),
            rs1_value: f(10),
            rs2_value: f(11),
            rd_pre_value: f(12),
            ..PortCells::default()
        };
        let (outs, early_prod) =
            verify_class_link_outputs(&link, &draw, f(13), cells).expect("link out");
        total_link_fields += outs.len();
        let expected_inner = draw.inc * f(17)
            + link
                .registers
                .iter()
                .zip(&draw.registers)
                .map(|(&r, &a)| a * cells.register(r))
                .sum::<F128>();
        assert_eq!(early_prod, f(13) * expected_inner);
    }
    assert_eq!(total_link_fields, 18);

    // RAM claims routed through verifier's member_targets.
    let vfold = f(191);
    let mu = f(193);
    let mu_prime = f(197);
    let draws = FamilyDraws {
        mu: Some(mu),
        mu_prime: Some(mu_prime),
        tau: vec![f(211); mul_geom.family.records],
        eta: vec![f(223); mul_geom.family.lowering.ports()],
        group: Vec::new(),
        mirror: Vec::new(),
    };
    let mul_ram = eval_class_ram_claims(
        &ctx,
        id,
        invocation,
        &mul_view,
        &mul_geom.family,
        &draws,
        &pref_tbl,
        0,
        &rbit_tbl,
        &aram_tbl,
        &r4_tbl,
        &r5_tbl,
        vfold,
        id_out4,
    )
    .expect("mul ram");
    assert_eq!(mul_ram.c_delta, mul_pref.c_delta);
    let mut cpu_ra = F128::zero();
    let mut cpu_wa5 = F128::zero();
    let mut cpu_wa4 = F128::zero();
    for g in 0..2usize {
        let cyc = (mul_headers[g * 4] & 0x03ff_ffff) as usize;
        let e4 = eq_index(&r_4, cyc).expect("e4");
        let e5 = eq_index(&r_5, cyc).expect("e5");
        for p in 0..3usize {
            let base = mul_headers[g * 4 + p + 1] as usize;
            for l in 0..4usize {
                let pt = [f((l & 1) as u128), f(((l >> 1) & 1) as u128), f(g as u128)];
                let w_in = mul_weights.evaluate(p, PortView::In, &pt).expect("eval");
                cpu_ra += e4 * w_in * eq_index(&a_ram, base + l).expect("ea");
            }
        }
        let wbase = mul_headers[g * 4 + 3] as usize;
        for l in 0..4usize {
            let d = lift.evaluate(mul_deltas[g * 4 + l]) * eq_index(&a_ram, wbase + l).expect("ea");
            cpu_wa5 += e5 * d;
            cpu_wa4 += e4 * d;
        }
    }
    assert_eq!(mul_ram.ra, vfold * cpu_ra);
    assert_eq!(mul_ram.wa_r5, cpu_wa5);
    assert_eq!(mul_ram.wa_r4, cpu_wa4);
    assert_eq!(
        mul_ram.write_target,
        cpu_wa5 + mu * cpu_wa4 + mu_prime * cpu_mul_delta
    );

    // Resident BigintRecordProjectionPlan directly from `sources.committed` (multi + singleton).
    let mut committed_bits: Vec<[u64; 4]> = (0..committed_rows)
        .map(|row| {
            [
                0x9e37_79b9_7f4a_7c15u64.wrapping_mul((row + 1) as u64),
                0xbf58_476d_1ce4_e5b9u64.wrapping_mul((row + 3) as u64),
                0x94d0_49bb_1331_11ebu64.wrapping_mul((row + 5) as u64),
                0xd6e8_feb8_6659_fd93u64.wrapping_mul((row + 7) as u64),
            ]
        })
        .collect();
    // Ensure valid row count covers all rects for both classes.
    let max_row = mul_red
        .pointer()
        .blocks()
        .iter()
        .chain(inv_red.pointer().blocks())
        .map(|b| b.rect().row as usize + 4)
        .max()
        .unwrap_or(4);
    assert!(max_row <= committed_rows);
    let committed_f128: Vec<F128> = committed_bits
        .iter()
        .flat_map(|row| {
            [
                F128::from_raw(u128::from(row[0]) | (u128::from(row[1]) << 64)),
                F128::from_raw(u128::from(row[2]) | (u128::from(row[3]) << 64)),
            ]
        })
        .collect();
    let committed_tbl = DeviceTable::from_host(&ctx, id_committed, &committed_f128).expect("comm");
    let _ = &mut committed_bits;

    assert!(finished.record_members.iter().all(|m| matches!(
        m.device_spec(),
        Some(HostedDeviceSpec::ResidentBigintRecord(_))
    )));
    // Unbound record plan must fail closed, and wrong proof scope must fail closed.
    assert!(mul_rec_plan
        .prepare_for_test(
            &ctx,
            Some(id.proof),
            &committed_tbl,
            &finished.record_members[0..1],
        )
        .is_err());
    mul_rec_plan
        .bind_reduction(id.proof, Arc::clone(&mul_red))
        .expect("bind mul red");
    inv_rec_plan
        .bind_reduction(id.proof, Arc::clone(&inv_red))
        .expect("bind inv red");
    let foreign_proof = ProofScope::fixture().expect("foreign proof");
    assert!(mul_rec_plan
        .prepare_for_test(
            &ctx,
            Some(foreign_proof),
            &committed_tbl,
            &finished.record_members[0..1],
        )
        .is_err());
    // Multi-record class (rounds = 1): device round poly & outputs match verifier BigintRecordCheck.
    let prepared_mul_rec = mul_rec_plan
        .prepare_for_test(
            &ctx,
            Some(id.proof),
            &committed_tbl,
            &finished.record_members[0..1],
        )
        .expect("prep mul rec");
    let ch0 = f(251);
    let coeff = f(257);
    let deg0 = mul_red.degrees()[0] as u8;
    let coeff_tbl = DeviceTable::from_host(&ctx, id_rec_coeff, &[coeff]).expect("coeff tbl");
    let dev_round = prepared_mul_rec
        .run_round_for_test(&ctx, 0, deg0, None, &coeff_tbl, id_rec_round_out)
        .expect("dev round");
    drop(rlink_tbl);
    let ch0_tbl = DeviceTable::from_host(&ctx, id_rlink, &[ch0]).expect("ch0");
    let dev_outs = prepared_mul_rec
        .run_outputs_for_test(&ctx, Some(&ch0_tbl), id_ind_out)
        .expect("dev outs");
    let direct_outs = eval_committed_indicators(
        &ctx,
        &committed_tbl,
        &mul_red,
        Some(&ch0_tbl),
        id_ind_blks,
        id_ind_out,
    )
    .expect("direct ind");
    assert_eq!(
        dev_outs,
        mul_red
            .outputs_from_indicators(&[ch0], &direct_outs)
            .expect("mul terminal")
    );
    // Reconstruct round polynomial p(X) = c_0 + c_1 X + c_2 X^2 + ... from wire order [c_0, c_2..c_d, c_1].
    let inv_coeff = coeff.inverse().expect("inv");
    let c0 = dev_round[0] * inv_coeff;
    let c1 = dev_round[usize::from(deg0)] * inv_coeff;
    let mut eval_at_ch0 = c0 + c1 * ch0;
    let mut pow = ch0 * ch0;
    for &raw in dev_round.iter().take(usize::from(deg0)).skip(1) {
        eval_at_ch0 += (raw * inv_coeff) * pow;
        pow *= ch0;
    }
    let mul_check = mul_red.member(dev_outs.clone()).expect("mul check");
    assert_eq!(
        mul_check.expected_final_claim(&[ch0]).expect("final"),
        eval_at_ch0
    );
    // Verify `with_checks` visits the real BigintRecordCheck.
    let mut visited = 0usize;
    prepared_mul_rec
        .with_checks(&[&dev_outs], &mut |checks| {
            visited = checks.len();
            assert_eq!(
                checks[0].expected_final_claim(&[ch0]).expect("v"),
                eval_at_ch0
            );
            Ok(())
        })
        .expect("with checks");
    assert_eq!(visited, 1);

    // Singleton class (rounds = 0): zero rounds, terminal indicators match verifier BigintRecordCheck.
    let prepared_inv_rec = inv_rec_plan
        .prepare_for_test(
            &ctx,
            Some(id.proof),
            &committed_tbl,
            &finished.record_members[1..2],
        )
        .expect("prep inv rec");
    let inv_outs = prepared_inv_rec
        .run_outputs_for_test(&ctx, None, id_ind_out)
        .expect("inv outs");
    let inv_direct = eval_committed_indicators(
        &ctx,
        &committed_tbl,
        &inv_red,
        None,
        id_ind_blks,
        id_ind_out,
    )
    .expect("inv direct");
    assert_eq!(
        inv_outs,
        inv_red
            .outputs_from_indicators(&[], &inv_direct)
            .expect("inv terminal")
    );
    let inv_check = inv_red.member(inv_outs.clone()).expect("inv check");
    let _ = inv_check
        .expected_final_claim(&[])
        .expect("singleton check");

    // Advice coverage + ResidentBridge zero host fallback.
    let z = F128::zero();
    let mul_count = eq_index(&r_3, 5).expect("eq") + eq_index(&r_3, 19).expect("eq");
    let inv_count = eq_index(&r_3, 27).expect("eq");
    let router_vals = RouterCycleValues {
        rs1_value: z,
        rs2_value: z,
        rd_pre_value: z,
        imm: z,
        fall_through_pc: z,
        pc_plus_imm: z,
        pc: z,
        next_pc: z,
        variant_bits: z,
        variant: z,
        advice: Some(mul_count + inv_count),
        shift_kind: z,
        pos_ra_0: z,
        pos_ra_1: z,
        ram_read_value: z,
        access_kind: z,
        inc: None,
        key_kind: z,
        branch: z,
        should_branch: z,
        exit: None,
        common_inc_link: None,
        ports: PortLinkValues::default(),
        straddle: None,
    };
    let cycle_vals = BigintCycleValues {
        pushed: vec![F128::zero(); 4],
        inc: Some(F128::zero()),
        lane: F128::zero(),
        owned_tag: Some(F128::zero()),
        coverage: vec![mul_count, inv_count],
    };
    assert!(verify_advice_coverage(&router_vals, F128::zero(), placement, &cycle_vals).is_ok());

    let reg_endpoints = sample_native_endpoints(placement);
    let mut reg_t = fresh_transcript(12);
    let mut reg_v = VectorProver::for_statement(
        PhaseTable::for_phases([registration_phase(placement)])
            .expect("reg phase")
            .planned_phases(),
    );
    let mut reg_gate = RegistrationGate::new(
        id.proof,
        1,
        1,
        RegistrationRoute::BigintOnly { has_bigint: true },
        Some(placement),
        &reg_endpoints,
    )
    .expect("reg gate");
    let reg_token = reg_gate
        .issue_after_normalize(&reg_t, 0, 0, None)
        .expect("reg token");
    let bridge = Arc::new(
        ResidentBridge::with_bound_registration(
            placement,
            vec![mul_view.clone(), inv_view.clone()],
            None,
            reg_gate,
            reg_token,
        )
        .expect("with registration"),
    );
    let mul_link =
        ClassLink::new(BigintFlavour::from_index(0).expect("fl"), 1).expect("mul class link");
    let mul_draw = ClassLinkDraw {
        r_link: r_link_mul.to_vec(),
        registers: alphas_mul.to_vec(),
        inc: f(13),
    };
    // Class link target must fail closed before scratch binding, then match device/CPU `z_link`.
    assert!(bridge
        .class_link_target(&mul_link, &mul_draw, &r_bit)
        .is_err());
    bridge
        .bind_link_scratch(ctx.clone(), id, invocation, link_scratch)
        .expect("bind link scratch");
    assert_eq!(
        bridge
            .class_link_target(&mul_link, &mul_draw, &r_bit)
            .expect("class link target"),
        mul_zlink
    );
    assert_ne!(mul_zlink, F128::zero());
    // Live arithmetic callback that fails to advance transcript must be rejected.
    let noop_bridge = ResidentBridge::with_arithmetic(
        placement,
        vec![mul_view.clone(), inv_view.clone()],
        Some(ResidentArithmetic::Live(Box::new(|_, _, _| {
            Err(BinaryJoltProverError::Device(Box::new(
                BigintScheduleError::Shape("noop"),
            )))
        }))),
    )
    .expect("noop bridge");
    assert!(noop_bridge
        .prove_arithmetic(checked.families(), &mut fresh_transcript(9), &mut v_prep)
        .is_err());
    assert!(bridge
        .prove_arithmetic(checked.families(), &mut fresh_transcript(9), &mut v_prep)
        .is_err());
    let reg_leaves = NormalizedLeaves {
        bigint_native: reg_endpoints,
        ..Default::default()
    };
    let bound_run = bridge
        .register(checked.families(), &reg_leaves, &mut reg_t, &mut reg_v)
        .expect("bound register");
    let prov = bound_run
        .registration_provenance()
        .expect("resident bridge with_registration must emit provenance");
    assert_eq!(prov.proof, id.proof);
    assert_eq!(prov.generation, 1);
    assert_eq!(prov.vector_start, 0);
    assert_eq!(prov.proof_start, 0);
    assert!(prov.proof_end > 0);
    {
        let mut t_spec = fresh_transcript(12);
        let mut v_spec = reg_vectors(placement);
        let spec_leaves = NormalizedLeaves {
            native: Vec::new(),
            advice: Vec::new(),
            auxiliary: Vec::new(),
            bigint_native: sample_native_endpoints(placement),
        };
        let mut spec_run = bridge
            .register(checked.families(), &spec_leaves, &mut t_spec, &mut v_spec)
            .expect("spec run");
        let pref_members = spec_run.prefix_members().expect("prefix members");
        assert!(!pref_members.is_empty());
        assert!(pref_members.iter().all(|m| matches!(
            m.device_spec(),
            Some(HostedDeviceSpec::ResidentBigintPrefix(_))
        )));
        spec_run
            .finish_prefix(&r_bit, &alphas, f(1), vec![f(2), f(3), f(4)], f(5))
            .expect("finish pref");
        let cyc_member = spec_run
            .cycle_member(checked.families())
            .expect("cycle member");
        assert!(matches!(
            cyc_member.device_spec(),
            Some(HostedDeviceSpec::ResidentBigintCycle(_))
        ));
    }
    let fam_witness = FamilyWitness::with_resident_bigint(
        None,
        ResidentBigintSource::new(*placement.counts(), bridge),
        None,
    );
    assert!(fam_witness.committed_rows(&[], checked.families()).is_err());

    include!("ports.inc");

    let closed = close_bigint_claims(Vec::new(), &[], &[], Vec::new(), None, None).expect("close");
    assert!(closed.bigint.is_none());
}
