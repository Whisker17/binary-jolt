use super::*;

/// Drives `BigintCyclesGroup` through the active kernel backend (`cycles_host.cpp` on CPU,
/// `bigint_cycles.cu` on CUDA) on `trace` and `classes`, checking every round message
/// `[c0, c2, 0, 0, 0, c1]`, terminal wire field, `final_claim`, sumcheck round consistency,
/// `z_link`, and `BigintCyclesGroup::stage` attachments against an independent dense CPU oracle.
pub(super) fn assert_group_parity(
    trace: &TraceFixture,
    classes: &[ClassFixture],
    include_cycle_join: bool,
    poison_scratch: bool,
) {
    let log_t = trace.log_t;
    let cycles = 1usize << log_t;
    let addr_bits = 12u32;
    let id = test_identity(log_t as u32, addr_bits);
    let invocation = 1u64;

    let placed = placed_classes_for(log_t, classes);
    assert_eq!(placed.len(), classes.len());

    let mut shape = Shape::new(log_t as u32, 1, Vec::new());
    let class_specs_decl: Vec<(usize, bool)> = classes
        .iter()
        .zip(&placed)
        .map(|(cf, pc)| {
            let rec_log = pc.ports().expect("ports").capacity_log() as usize;
            (rec_log, cf.has_link)
        })
        .collect();
    let cycles_layout =
        BigintCyclesLayout::declare(&mut shape, log_t, &class_specs_decl, 0).expect("declare");

    let id_w_rs1 = shape.table::<u64>(cycles, 0..=0).expect("rs1");
    let id_w_rs2 = shape.table::<u64>(cycles, 0..=0).expect("rs2");
    let id_w_rd = shape.table::<u64>(cycles, 0..=0).expect("rd");
    let id_w_inc = shape.table::<u64>(cycles, 0..=0).expect("inc");
    let id_idx = shape.table::<u32>(cycles, 0..=0).expect("idx");
    let image_bytes_off = 0usize;
    let image_endpoints_off = 8 * 256;
    let image_len = image_endpoints_off + 1 + trace.row_count * 5;
    let id_image = shape.table::<F128>(image_len, 0..=0).expect("image");
    let eq_r3_lo = log_t / 2;
    let eq_r3_hi = log_t - eq_r3_lo;
    let endpoint_len = SCANNED_FIELDS + (1usize << eq_r3_lo) + (1usize << eq_r3_hi);
    let id_endpoint = shape.table::<F128>(endpoint_len, 0..=0).expect("endpoint");

    let mut id_headers = Vec::new();
    let mut id_olds = Vec::new();
    let mut id_deltas = Vec::new();
    let mut id_faults = Vec::new();
    for (cf, pc) in classes.iter().zip(&placed) {
        let tiles = pc.ports().expect("ports");
        let n = cf.cycles.len().max(1);
        id_headers.push(shape.table::<u32>(4 * n, 0..=0).expect("h"));
        id_olds.push(
            shape
                .table::<u64>(n * tiles.bases().len() * tiles.words(), 0..=0)
                .expect("o"),
        );
        id_deltas.push(shape.table::<u64>(n * tiles.words(), 0..=0).expect("d"));
        id_faults.push(shape.table::<u32>(2, 0..=0).expect("f"));
    }

    let num_links = classes.iter().filter(|c| c.has_link).count();
    let first_round_draw = num_links + usize::from(include_cycle_join);
    let id_draws = shape
        .table::<F128>(first_round_draw + log_t, 0..=0)
        .expect("draws");
    let id_round_out = shape.table::<F128>(6, 0..=0).expect("round out");
    let max_wire = classes.len() * 3 + 1 + 10;
    let id_term_out = shape.table::<F128>(max_wire, 0..=0).expect("term out");

    let max_rec_log = class_specs_decl
        .iter()
        .map(|&(rb, _)| rb)
        .max()
        .unwrap_or(0);
    let id_rbit = shape.table::<F128>(6, 0..=0).expect("rbit");
    let id_rlink = shape
        .table::<F128>(max_rec_log.max(1), 0..=0)
        .expect("rlink");
    let id_ralpha = shape.table::<F128>(3, 0..=0).expect("ralpha");
    let id_zeq = shape
        .table::<F128>(split_eq_fields(max_rec_log), 0..=0)
        .expect("zeq");
    let id_zpart = shape.table::<F128>(MAX_ROUND_BLOCKS, 0..=0).expect("zpart");
    let id_zout = shape.table::<F128>(1, 0..=0).expect("zout");

    let ctx = test_context(&shape);

    let w_inc = DeviceTable::from_host(&ctx, id_w_inc, &trace.words[0]).expect("w_inc");
    let w_rs1 = DeviceTable::from_host(&ctx, id_w_rs1, &trace.words[1]).expect("w_rs1");
    let w_rs2 = DeviceTable::from_host(&ctx, id_w_rs2, &trace.words[2]).expect("w_rs2");
    let w_rd = DeviceTable::from_host(&ctx, id_w_rd, &trace.words[3]).expect("w_rd");
    let idx_dev = DeviceTable::from_host(&ctx, id_idx, &trace.indices).expect("idx");

    let mut image_host = vec![F128::zero(); image_len];
    let byte_tbl = build_byte_table(&trace.r_bit);
    image_host[image_bytes_off..image_bytes_off + 8 * 256].copy_from_slice(&byte_tbl);
    for r in 0..trace.row_count {
        let base = image_endpoints_off + 1 + r * 5;
        image_host[base] = lift_word(&trace.r_bit, trace.row_imm[r]);
        let flags_hi = if trace.row_advice[r] { 2u64 } else { 0u64 };
        image_host[base + 4] = pack_u64(0, flags_hi);
    }
    let image_dev = DeviceTable::from_host(&ctx, id_image, &image_host).expect("image");

    let source_cols = trace.source_cols();
    let native_openings: [F128; NUM_SOURCES] =
        std::array::from_fn(|s| eval_mle(&source_cols[s], &trace.r_3));
    let mut endpoint_host = vec![F128::zero(); endpoint_len];
    endpoint_host[0] = native_openings[1];
    endpoint_host[1] = native_openings[2];
    endpoint_host[2] = native_openings[3];
    endpoint_host[5] = native_openings[0];
    endpoint_host[8] = native_openings[5];
    endpoint_host[12] = native_openings[4];
    let eq_lo = equality_table(&trace.r_3[..eq_r3_lo]).expect("eq_lo");
    let eq_hi = equality_table(&trace.r_3[eq_r3_lo..]).expect("eq_hi");
    endpoint_host[SCANNED_FIELDS..SCANNED_FIELDS + eq_lo.len()].copy_from_slice(&eq_lo);
    endpoint_host[SCANNED_FIELDS + eq_lo.len()..].copy_from_slice(&eq_hi);
    let endpoint_dev = DeviceTable::from_host(&ctx, id_endpoint, &endpoint_host).expect("endpoint");

    let mut words_addrs = [0u64; 8];
    words_addrs[0] = w_rs1.device().addr() as u64;
    words_addrs[1] = w_rs2.device().addr() as u64;
    words_addrs[2] = w_rd.device().addr() as u64;
    words_addrs[5] = w_inc.device().addr() as u64;
    let resident = RouterCyclesResident {
        words: words_addrs,
        index: idx_dev.device().addr() as u64,
        rows: 0,
        image: image_dev.device().addr() as u64,
        image_bytes: image_bytes_off as u64,
        image_endpoints: image_endpoints_off as u64,
        row_count: trace.row_count as u64,
        endpoint: endpoint_dev.device().addr() as u64,
        cycles,
        prefix: trace.prefix,
        word_count: 6,
        sheets: 0,
        crossings: [0; 2],
        history_fault: 0,
    };

    if poison_scratch {
        let poison = f(0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0);
        let _ = DeviceTable::from_host(
            &ctx,
            cycles_layout.banks[0],
            &vec![poison; 2 * NUM_SOURCES * cycles_layout.bank_a_stride],
        )
        .expect("poison a");
        let _ = DeviceTable::from_host(
            &ctx,
            cycles_layout.banks[1],
            &vec![poison; 2 * NUM_SOURCES * cycles_layout.bank_b_stride],
        )
        .expect("poison b");
        let _ = DeviceTable::from_host(
            &ctx,
            cycles_layout.split_eq,
            &vec![poison; cycles_layout.split_eq_fields],
        )
        .expect("poison eq");
        let _ = DeviceTable::from_host(
            &ctx,
            cycles_layout.partials,
            &vec![poison; cycles_layout.partials_fields],
        )
        .expect("poison part");
    }

    let alpha_adv = mix(901);
    let alpha_imm = mix(902);
    let mut staged_classes = Vec::with_capacity(classes.len());
    let mut admitted = Vec::new();
    let mut draw_host = Vec::new();

    for (c_idx, (cf, pc)) in classes.iter().zip(&placed).enumerate() {
        let flavour = BigintFlavour::from_index(cf.flavour_idx).expect("flavour");
        let family_id = RamPortPlan::family(PortCall::Bigint(flavour));
        let tiles = pc.ports().expect("ports");
        let ports = tiles.bases().len();
        let rec_log = class_specs_decl[c_idx].0;
        let live = cf.cycles.len();
        let mut hdr = Vec::with_capacity(4 * live);
        for (i, &cyc) in cf.cycles.iter().enumerate() {
            hdr.push(cyc | (u32::from(cf.flavour_idx) << 26));
            hdr.push(cf.bases[i][0]);
            hdr.push(cf.bases[i][1]);
            hdr.push(if ports == 3 { cf.bases[i][2] } else { 0 });
        }
        let h_dev = DeviceTable::from_host(&ctx, id_headers[c_idx], &hdr).expect("h");
        let o_dev = ctx
            .reserve(id_olds[c_idx], live * ports * tiles.words())
            .expect("o");
        let d_dev = ctx
            .reserve(id_deltas[c_idx], live * tiles.words())
            .expect("d");
        let f_dev = DeviceTable::from_host(&ctx, id_faults[c_idx], &[0u32, 0]).expect("f");

        let view = ResidentBigintPortView::from_history(
            id,
            invocation,
            pc,
            FamilyHistory::Bigint {
                headers: h_dev,
                old: o_dev,
                deltas: d_dev,
            },
            f_dev,
        )
        .expect("view");

        let tau: Vec<F128> = (0..rec_log)
            .map(|i| mix(cf.seed + 100 + i as u64))
            .collect();
        let s_adv = mix(cf.seed + 201);
        let s_imm = mix(cf.seed + 202);
        let link = cf.has_link.then(|| {
            let r_link: Vec<F128> = (0..rec_log)
                .map(|i| mix(cf.seed + 300 + i as u64))
                .collect();
            let reg_mask = if ports == 3 { 7u8 } else { 3u8 };
            let reg_alphas: Vec<F128> = (0..ports).map(|i| mix(cf.seed + 400 + i as u64)).collect();
            let alpha_inc = mix(cf.seed + 410);
            let wire_fields = 2 + ports;
            admitted.push((
                ResidentCycleKind::PortLink {
                    family_id,
                    rounds: log_t,
                    output_slots: wire_fields,
                },
                wire_fields,
            ));
            draw_host.push(mix(cf.seed + 500));
            StagedClassLinkSpec {
                r_link,
                alpha_inc,
                reg_alphas,
                reg_mask,
                wire_fields,
            }
        });
        staged_classes.push(StagedClassSpec {
            view,
            family_id,
            tau,
            s_adv,
            s_imm,
            link,
        });
    }
    if include_cycle_join {
        admitted.push((
            ResidentCycleKind::BigintCycle {
                log_t,
                ported_classes: classes.len(),
                sends_scalar_cells: false,
            },
            3 * classes.len() + 1,
        ));
        draw_host.push(mix(8888));
    }
    assert_eq!(draw_host.len(), first_round_draw);
    draw_host.extend_from_slice(&trace.r_3);
    let draws_dev = DeviceTable::from_host(&ctx, id_draws, &draw_host).expect("draws");

    let (group, roles) = BigintCyclesGroup::stage_group(
        &ctx,
        &cycles_layout,
        &staged_classes,
        alpha_adv,
        alpha_imm,
        include_cycle_join,
        &admitted,
    )
    .expect("stage_group");
    for (slot, &role) in roles.iter().enumerate() {
        group.bind_draw(role, slot).expect("bind");
    }

    // Build independent CPU dense reference columns (`2^log_t` entries).
    let mut cpu_w_cols: Vec<Option<Vec<F128>>> = Vec::new();
    let mut cpu_p_adv_cols: Vec<Vec<F128>> = Vec::new();
    let mut cpu_p_imm_cols: Vec<Vec<F128>> = Vec::new();
    let mut cpu_c_cols: Vec<Vec<F128>> = Vec::new();
    let mut cpu_combined_weights = vec![vec![F128::zero(); cycles]; NUM_SOURCES];

    let mut coeff_cursor = 0usize;
    for (c_idx, spec) in staged_classes.iter().enumerate() {
        let cf = &classes[c_idx];
        let mut p_adv = vec![F128::zero(); cycles];
        let mut p_imm = vec![F128::zero(); cycles];
        let mut cov = vec![F128::zero(); cycles];
        for (rec, &cyc) in cf.cycles.iter().enumerate() {
            let e_tau = if spec.tau.is_empty() {
                F128::one()
            } else {
                eq_index(&spec.tau, rec).expect("eq tau")
            };
            p_adv[cyc as usize] += spec.s_adv * e_tau;
            p_imm[cyc as usize] += spec.s_imm * e_tau;
            cov[cyc as usize] += F128::one();
        }
        cpu_p_adv_cols.push(p_adv);
        cpu_p_imm_cols.push(p_imm);
        cpu_c_cols.push(cov);

        if let Some(link) = &spec.link {
            let coeff = draw_host[coeff_cursor];
            coeff_cursor += 1;
            let mut w_col = vec![F128::zero(); cycles];
            for (rec, &cyc) in cf.cycles.iter().enumerate() {
                let e_link = if link.r_link.is_empty() {
                    F128::one()
                } else {
                    eq_index(&link.r_link, rec).expect("eq link")
                };
                w_col[cyc as usize] += e_link;
            }
            for t in 0..cycles {
                let wt = coeff * w_col[t];
                cpu_combined_weights[0][t] += wt * link.alpha_inc;
                cpu_combined_weights[1][t] += wt * link.reg_alphas[0];
                cpu_combined_weights[2][t] += wt * link.reg_alphas[1];
                if link.reg_alphas.len() == 3 {
                    cpu_combined_weights[3][t] += wt * link.reg_alphas[2];
                }
            }
            cpu_w_cols.push(Some(w_col));
        } else {
            cpu_w_cols.push(None);
        }
    }
    let cyc_coeff = include_cycle_join.then(|| {
        let c = draw_host[coeff_cursor];
        coeff_cursor += 1;
        c
    });
    if let Some(cc) = cyc_coeff {
        for c_idx in 0..classes.len() {
            for t in 0..cycles {
                cpu_combined_weights[4][t] += cc * alpha_adv * cpu_p_adv_cols[c_idx][t];
                cpu_combined_weights[5][t] += cc * alpha_imm * cpu_p_imm_cols[c_idx][t];
            }
        }
    }

    // Check `z_link` parity via `eval_class_link_target`.
    let rbit_dev = DeviceTable::from_host(&ctx, id_rbit, &trace.r_bit_pt).expect("rbit");
    for (c_idx, spec) in staged_classes.iter().enumerate() {
        let Some(link) = &spec.link else {
            continue;
        };
        let rlink_dev = (!link.r_link.is_empty())
            .then(|| DeviceTable::from_host(&ctx, id_rlink, &link.r_link).expect("rlink"));
        let ralpha_dev = DeviceTable::from_host(&ctx, id_ralpha, &link.reg_alphas).expect("ralpha");
        let gpu_z = eval_class_link_target(
            &ctx,
            id,
            invocation,
            &spec.view,
            &rbit_dev,
            rlink_dev.as_ref(),
            &ralpha_dev,
            id_zeq,
            id_zpart,
            id_zout,
        )
        .expect("z_link");
        let cf = &classes[c_idx];
        let mut cpu_z = F128::zero();
        for (rec, &bases) in cf.bases.iter().enumerate() {
            let e_link = if link.r_link.is_empty() {
                F128::one()
            } else {
                eq_index(&link.r_link, rec).expect("eq")
            };
            let mut sum = F128::zero();
            for (p, &a) in link.reg_alphas.iter().enumerate() {
                let addr = id.lowest_address + 8 * u64::from(bases[p]);
                sum += a * lift_word(&trace.r_bit, addr);
            }
            cpu_z += e_link * sum;
        }
        assert_eq!(gpu_z, cpu_z, "z_link mismatch on class {c_idx}");
    }

    // Run every sumcheck round 0..log_t and compare all 6 message slots against CPU.
    let mut cpu_w_cur = cpu_combined_weights;
    let mut cpu_s_cur: Vec<Vec<F128>> = source_cols.to_vec();
    let mut prev_eval: Option<F128> = None;

    for round in 0..log_t {
        let half = cpu_w_cur[0].len() / 2;
        let mut q0 = F128::zero();
        let mut q1 = F128::zero();
        let mut c2 = F128::zero();
        for i in 0..half {
            for s in 0..NUM_SOURCES {
                let w0 = cpu_w_cur[s][2 * i];
                let w1 = cpu_w_cur[s][2 * i + 1];
                let s0 = cpu_s_cur[s][2 * i];
                let s1 = cpu_s_cur[s][2 * i + 1];
                q0 += w0 * s0;
                q1 += w1 * s1;
                c2 += (w0 + w1) * (s0 + s1);
            }
        }
        let c1 = q0 + q1 + c2;
        let expected_msg = [q0, c2, F128::zero(), F128::zero(), F128::zero(), c1];

        if let Some(prev) = prev_eval {
            assert_eq!(q0 + q1, prev, "round consistency at round {round}");
        }

        let base_msg: [F128; 6] = std::array::from_fn(|k| mix(7000 + round as u64 * 10 + k as u64));
        let round_out = DeviceTable::from_host(&ctx, id_round_out, &base_msg).expect("round out");
        let mut round_tables = vec![
            group.banks[0].clone(),
            group.banks[1].clone(),
            group.split_eq.clone(),
            group.partials.clone(),
            group.config.clone(),
            group.fault_ordered.clone(),
            w_inc.ordered_fields(),
            w_rs1.ordered_fields(),
            w_rs2.ordered_fields(),
            w_rd.ordered_fields(),
            idx_dev.ordered_fields(),
            image_dev.clone(),
            draws_dev.clone(),
            round_out.clone(),
        ];
        round_tables.extend(group.header_tables.iter().cloned());
        dispatch_kernel(
            &ctx,
            "bjg_bigint_cycles_round",
            round_tables.iter(),
            |stream| {
                group
                    .enqueue_group_round_with(
                        round_out.device_mut(),
                        stream,
                        |table| Ok(table.device().addr() as u64),
                        |slot| {
                            Ok(draws_dev
                                .device()
                                .wrapping_byte_add(slot * size_of::<F128>())
                                .addr() as u64)
                        },
                        resident,
                        round,
                        first_round_draw,
                    )
                    .expect("enqueue round")
            },
        )
        .expect("dispatch round");
        let got_msg = round_out.to_host().expect("read round out");
        for k in 0..6 {
            assert_eq!(
                got_msg[k] + base_msg[k],
                expected_msg[k],
                "round {round} slot {k} mismatch (log_t={log_t}, prefix={})",
                trace.prefix
            );
        }

        let r = trace.r_3[round];
        prev_eval = Some(q0 + r * (c1 + r * c2));
        for s in 0..NUM_SOURCES {
            cpu_w_cur[s] = fold_col(&cpu_w_cur[s], r);
            cpu_s_cur[s] = fold_col(&cpu_s_cur[s], r);
        }
    }

    group.check_fault().expect("clean fault latch");
    assert_eq!(group.fault.to_host().expect("fault")[0], 0);

    let native_wire = RouterCycleValues {
        rs1_value: native_openings[1],
        rs2_value: native_openings[2],
        rd_pre_value: native_openings[3],
        imm: native_openings[5],
        fall_through_pc: F128::zero(),
        pc_plus_imm: F128::zero(),
        pc: F128::zero(),
        next_pc: F128::zero(),
        variant_bits: F128::zero(),
        variant: F128::zero(),
        advice: Some(native_openings[4]),
        shift_kind: F128::zero(),
        pos_ra_0: F128::zero(),
        pos_ra_1: F128::zero(),
        ram_read_value: F128::zero(),
        access_kind: F128::zero(),
        inc: Some(native_openings[0]),
        key_kind: F128::zero(),
        branch: F128::zero(),
        should_branch: F128::zero(),
        exit: None,
        common_inc_link: None,
        ports: PortLinkValues::default(),
        straddle: None,
    };

    let mut total_scaled_final = F128::zero();
    for (slot, &role) in roles.iter().enumerate() {
        let member = ResidentBigintCycleMember {
            group: Arc::clone(&group),
            role,
            is_leader: slot + 1 == roles.len(),
        };
        let wire_len = member.wire_fields();
        let term_out = DeviceTable::from_host(&ctx, id_term_out, &vec![F128::zero(); max_wire])
            .expect("term out");
        let split = (wire_len / 2).max(1);
        let mut term_tables = vec![
            group.banks[0].clone(),
            group.banks[1].clone(),
            group.split_eq.clone(),
            group.partials.clone(),
            group.config.clone(),
            group.fault_ordered.clone(),
            endpoint_dev.clone(),
            term_out.clone(),
        ];
        term_tables.extend(group.header_tables.iter().cloned());
        dispatch_kernel(
            &ctx,
            "bjg_bigint_cycles_terminal",
            term_tables.iter(),
            |stream| {
                group
                    .enqueue_member_terminal_with(
                        role,
                        term_out.device_mut(),
                        stream,
                        |table| Ok(table.device().addr() as u64),
                        resident,
                        0,
                        split,
                        0,
                    )
                    .expect("term 1")
            },
        )
        .expect("dispatch term 1");
        if split < wire_len {
            dispatch_kernel(
                &ctx,
                "bjg_bigint_cycles_terminal",
                term_tables.iter(),
                |stream| {
                    group
                        .enqueue_member_terminal_with(
                            role,
                            term_out.device_mut(),
                            stream,
                            |table| Ok(table.device().addr() as u64),
                            resident,
                            split,
                            wire_len - split,
                            split,
                        )
                        .expect("term 2")
                },
            )
            .expect("dispatch term 2");
        }
        let wire = &term_out.to_host().expect("read term")[..wire_len];
        let coeff = draw_host[slot];
        let dev_term = member
            .terminal(coeff, wire, Some(&native_wire))
            .expect("member terminal");
        assert_eq!(dev_term.coefficient, coeff);
        assert_eq!(dev_term.output_claims, wire);

        match role {
            ResidentCycleRole::ClassLink { class_idx, .. } => {
                let expected_w = eval_mle(cpu_w_cols[class_idx].as_ref().unwrap(), &trace.r_3);
                let link = staged_classes[class_idx].link.as_ref().unwrap();
                let mut expected_wire = vec![expected_w, native_openings[0]];
                expected_wire.push(native_openings[1]);
                expected_wire.push(native_openings[2]);
                if link.reg_alphas.len() == 3 {
                    expected_wire.push(native_openings[3]);
                }
                assert_eq!(
                    wire,
                    expected_wire.as_slice(),
                    "ClassLink {class_idx} wire mismatch"
                );
                let mut rhs = link.alpha_inc * native_openings[0]
                    + link.reg_alphas[0] * native_openings[1]
                    + link.reg_alphas[1] * native_openings[2];
                if link.reg_alphas.len() == 3 {
                    rhs += link.reg_alphas[2] * native_openings[3];
                }
                assert_eq!(dev_term.final_claim, expected_w * rhs);
            }
            ResidentCycleRole::BigintCycle { .. } => {
                let c = classes.len();
                let mut expected_wire = Vec::with_capacity(3 * c + 1);
                for col in &cpu_p_adv_cols[..c] {
                    expected_wire.push(eval_mle(col, &trace.r_3));
                }
                for col in &cpu_p_imm_cols[..c] {
                    expected_wire.push(eval_mle(col, &trace.r_3));
                }
                expected_wire.push(native_openings[0]);
                for col in &cpu_c_cols[..c] {
                    expected_wire.push(eval_mle(col, &trace.r_3));
                }
                assert_eq!(wire, expected_wire.as_slice(), "BigintCycle wire mismatch");
            }
        }
        total_scaled_final += dev_term.coefficient * dev_term.final_claim;
    }
    assert_eq!(
        total_scaled_final,
        prev_eval.unwrap(),
        "final_claim disagrees with last round polynomial evaluation at r_3"
    );

    // Release the test group's arena leases and verify the prover's `BigintCyclesGroup::stage`
    // entry point constructs matching `ResidentCycleAttachment`s on the same context.
    drop(group);
    let attachments = BigintCyclesGroup::stage(
        &ctx,
        &cycles_layout,
        &staged_classes,
        alpha_adv,
        alpha_imm,
        include_cycle_join,
        &admitted,
    )
    .expect("stage");
    assert_eq!(attachments.len(), admitted.len());
    let live_classes = classes.iter().filter(|c| !c.cycles.is_empty()).count();
    for (slot, (att, &(kind, wire))) in attachments.iter().zip(&admitted).enumerate() {
        assert_eq!(att.kind, kind);
        assert_eq!(att.producer.wire_fields(), wire);
        att.producer.bind_coefficient_draw(slot).expect("bind");
        att.producer.check_fault().expect("staged fault");
        let mut inputs = Vec::new();
        att.producer.collect_inputs(&mut inputs);
        let expected_inputs = if slot + 1 == attachments.len() {
            6 + live_classes
        } else {
            0
        };
        assert_eq!(inputs.len(), expected_inputs);
    }
}
