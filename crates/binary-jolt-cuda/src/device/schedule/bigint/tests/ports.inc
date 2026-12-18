{
    use crate::device::schedule::hosted_records::ports::compact::COMPACT_FLAG_SKIP_SAMPLE_ONE;

    // Unified compact PortProjectionPlan for multi-record MULMOD (m = 1, live = 2) and singleton
    // INVMOD (m = 0, live = 1) over Z2 ResidentBigintPortView + Prefix packet.
    let mut port_shape = Shape::new(log_t, 12, Vec::new());
    let id_pm_h = port_shape.table::<u32>(8, 0..=10).expect("h");
    let id_pm_o = port_shape.table::<u64>(24, 0..=10).expect("o");
    let id_pm_d = port_shape.table::<u64>(8, 0..=10).expect("d");
    let id_pm_f = port_shape.table::<u32>(2, 0..=10).expect("f");
    let lane_bits = mul_geom.family.lane_bits();
    let total_port_vars = lane_bits + mul_geom.family.records;

    // 5-bit port RAM address domain matches `mul_geom.family.bases[0].bits()`.
    let port_addr_bits = mul_geom.family.bases[0].bits();
    let port_id = identity(log_t, port_addr_bits as u32);
    let port_mul_headers = [
        5u32, 0, 8, 0, // record 0: base0 == base2 == 0 (within 5-bit RAM domain, words=4)
        19u32, 4, 12, 16, // record 1: disjoint bases within 5-bit RAM domain
    ];
    let mul_points = PortPoints {
        a_ram: a_ram[..port_addr_bits].to_vec(),
        r_4: r_4.to_vec(),
        r_5: r_5.to_vec(),
        r_bit: r_bit.to_vec(),
        r_3: Some(r_3.to_vec()),
        straddle: None,
    };
    let mul_mirror: Vec<Vec<MirrorCoefficients>> = mul_geom
        .family
        .bases
        .iter()
        .map(|layout| {
            let n = MirrorCoefficients::draws(layout);
            MirrorCoefficients::split(layout, &vec![F128::one(); n]).expect("mc")
        })
        .collect();
    let mul_reads0 = PortReads::compile(
        &mul_geom.family,
        &mul_points,
        &vec![F128::zero(); lane_bits],
        Some(&mul_mirror),
    )
    .expect("mul reads0");
    let mul_draws = FamilyDraws {
        tau: vec![f(211); mul_geom.family.records],
        eta: vec![f(223); mul_geom.family.lowering.ports()],
        mu: Some(mu),
        mu_prime: Some(mu_prime),
        mirror: mul_mirror.clone(),
        group: Vec::new(),
    };
    let mul_port_fields = RamPortFields {
        virtual_readers: 1,
        read_writers: 1,
        value_writers: 1,
    };
    let mul_port_members = family_members(
        &mul_geom.family,
        &mul_reads0,
        &mul_draws,
        vfold,
        mul_port_fields,
    )
    .expect("mul port members");
    let mul_group_degrees: Vec<Vec<usize>> = mul_port_members
        .iter()
        .map(|m| m.check().degrees())
        .collect();
    let mul_port_rels: Vec<RecordRelation> = mul_port_members
        .iter()
        .map(|m| m.check().relation())
        .collect();
    let port_group = Group {
        family: Family::Port { id: mul_geom.id },
        degrees: mul_group_degrees.clone(),
        sender: 0,
        fields: pf.schedule().fields[0],
    };
    assert_eq!(
        expected_port_relations(mul_geom, port_group.degrees.len()).expect("exp rels"),
        mul_port_rels
    );
    let port_plan = PortProjectionPlan::declare(&mut port_shape, mul_geom, &port_group, 0, 0)
        .expect("port plan");
    // End-to-end production wiring: declare_bigint_ports -> attach_resident_bigint (bind_port_views
    // + bind_link_scratch) -> register -> stage_slots -> prepare_records (auto bind_record_reductions).
    #[cfg(not(feature = "cuda"))]
    {
        let mut prod_shape = Shape::new(log_t, 16, Vec::new());
        let id_pmh = prod_shape.table::<u32>(8, 0..=15).expect("pmh");
        let id_pmo = prod_shape.table::<u64>(24, 0..=15).expect("pmo");
        let id_pmd = prod_shape.table::<u64>(8, 0..=15).expect("pmd");
        let id_pih = prod_shape.table::<u32>(4, 0..=15).expect("pih");
        let id_pio = prod_shape.table::<u64>(8, 0..=15).expect("pio");
        let id_pid = prod_shape.table::<u64>(4, 0..=15).expect("pid");
        let id_pf = prod_shape.table::<u32>(2, 0..=15).expect("pf");
        let id_pcomm = prod_shape
            .table::<F128>(committed_rows * 2, 0..=15)
            .expect("pcomm");
        prod_shape
            .memory_bytecode(checked.log_K_bytecode())
            .expect("memory_bytecode");
        prod_shape
            .declare_bigint_ports(&checked, 256)
            .expect("declare_bigint_ports");
        let prod_layout = prod_shape
            .bigint_ports_for(checked.families())
            .expect("bigint_ports");
        assert_eq!(prod_layout.bytecode_plans.records().len(), 2);
        assert_eq!(prod_layout.bytecode_plans.ports().len(), 2);
        let prod_backend = CudaBackend::backed(&prod_shape).expect("backed");
        let prod_session = prod_backend.session(&prod_shape).expect("session");
        let pctx = prod_session.context();
        let prod_id = identity(log_t, addr_bits);
        let prod_fault = DeviceTable::from_host(pctx, id_pf, &[0u32, 0]).expect("prod fault");
        let prod_mul_view = ResidentBigintPortView::from_history(
            prod_id,
            invocation,
            mul_class,
            FamilyHistory::Bigint {
                headers: DeviceTable::from_host(pctx, id_pmh, &mul_headers).expect("h"),
                old: DeviceTable::from_host(pctx, id_pmo, &mul_old).expect("o"),
                deltas: DeviceTable::from_host(pctx, id_pmd, &mul_deltas).expect("d"),
            },
            prod_fault.clone(),
        )
        .expect("prod mul view");
        let prod_inv_view = ResidentBigintPortView::from_history(
            prod_id,
            invocation,
            inv_class,
            FamilyHistory::Bigint {
                headers: DeviceTable::from_host(pctx, id_pih, &inv_headers).expect("h"),
                old: DeviceTable::from_host(pctx, id_pio, &inv_old).expect("o"),
                deltas: DeviceTable::from_host(pctx, id_pid, &inv_deltas).expect("d"),
            },
            prod_fault,
        )
        .expect("prod inv view");
        let prod_source = prod_session
            .attach_resident_bigint(
                prod_id.proof,
                &checked,
                vec![prod_mul_view, prod_inv_view],
                prod_id,
                invocation,
                None,
            )
            .expect("attach_resident_bigint");
        // bind_link_scratch ran inside attach_resident_bigint -> real z_link works immediately.
        assert_eq!(
            prod_source
                .bridge()
                .class_link_target(&mul_link, &mul_draw, &r_bit)
                .expect("attached z_link"),
            mul_zlink
        );
        // bind_port_views ran inside attach_resident_bigint -> proof scope matches.
        assert!(prod_layout.bytecode_plans.ports()[0]
            .check_bound_proof(prod_id.proof)
            .is_ok());
        // register -> stage_slots -> prepare_records automatically binds BigintRecordReductions.
        let mut t_live = fresh_transcript(31);
        let mut v_live = reg_vectors(placement);
        let live_leaves = NormalizedLeaves {
            native: Vec::new(),
            advice: Vec::new(),
            auxiliary: Vec::new(),
            bigint_native: sample_native_endpoints(placement),
        };
        let mut live_run = prod_source
            .bridge()
            .register(checked.families(), &live_leaves, &mut t_live, &mut v_live)
            .expect("live register");
        let live_gathers = live_run.registered().gathers().len();
        prod_session
            .resident_bigint_session(prod_id.proof)
            .expect("resident session")
            .stage_slots(&prod_session, prod_layout, live_gathers, 3)
            .expect("live stage_slots");
        assert!(prod_session
            .take_resident_slots_prefix(prod_id.proof)
            .is_some());
        live_run
            .finish_prefix(
                &r_bit,
                &vec![f(2); live_gathers],
                f(77),
                vec![f(10), f(11), f(12)],
                f(88),
            )
            .expect("live finish_prefix");
        let mut v_live_rec = VectorProver::for_statement(
            PhaseTable::for_phases([record_phase(placement).expect("phase")])
                .expect("pt")
                .planned_phases(),
        );
        let live_finished = live_run
            .prepare_records(
                checked.families(),
                cycle_vals_prep.clone(),
                &r_3,
                &mut t_live,
                &mut v_live_rec,
            )
            .expect("live prepare_records");
        let prod_comm = DeviceTable::from_host(pctx, id_pcomm, &committed_f128).expect("prod comm");
        // Record projection plan is ALREADY bound under prod_id.proof without manual bind_reduction.
        assert!(prod_layout.bytecode_plans.records()[0]
            .prepare_for_test(
                pctx,
                Some(prod_id.proof),
                &prod_comm,
                &live_finished.record_members[0..1],
            )
            .is_ok());
        assert_eq!(
            prod_layout.cycles.as_ref().expect("cycles").num_classes,
            placement.ported().count()
        );
    }
    let port_ctx = test_context(&port_shape);
    let port_fault = DeviceTable::from_host(&port_ctx, id_pm_f, &[0u32, 0]).expect("pf");
    let port_view = ResidentBigintPortView::from_history(
        port_id,
        invocation,
        mul_class,
        FamilyHistory::Bigint {
            headers: DeviceTable::from_host(&port_ctx, id_pm_h, &port_mul_headers).expect("h"),
            old: DeviceTable::from_host(&port_ctx, id_pm_o, &mul_old).expect("o"),
            deltas: DeviceTable::from_host(&port_ctx, id_pm_d, &mul_deltas).expect("d"),
        },
        port_fault,
    )
    .expect("pv");
    port_plan
        .bind_source(PortSourceBinding::Bigint {
            view: Box::new(port_view),
            expected_identity: port_id,
            expected_invocation: invocation,
            prefix: None,
        })
        .expect("bind bigint source");
    assert!(port_plan.check_bound_proof(port_id.proof).is_ok());
    assert!(port_plan.check_bound_proof(foreign_proof).is_err());

    let mul_writer = mul_class.ports().expect("mul ports").writer();
    let mul_records: Vec<PortRecord> = (0..2usize)
        .map(|g| PortRecord {
            flavour: Some(0),
            cycle: (port_mul_headers[g * 4] & 0x03ff_ffff) as usize,
            bases: (0..3usize)
                .map(|p| port_mul_headers[g * 4 + 1 + p] as usize)
                .collect(),
            words: vec![(
                WordSource::Increment(mul_writer),
                Lanes::from(&mul_deltas[g * 4..(g + 1) * 4]),
            )],
        })
        .collect();
    let mul_pushed_fn = |port: usize, view: PortView, row: usize| {
        let pt: Vec<F128> = (0..total_port_vars)
            .map(|b| f(((row >> b) & 1) as u128))
            .collect();
        mul_weights.evaluate(port, view, &pt).expect("mul pushed")
    };
    let mul_witness = PortWitness {
        family: &mul_geom.family,
        points: &mul_points,
        records: &mul_records,
        mirror: Some(&mul_mirror),
        pushed: &mul_pushed_fn,
    };
    let mul_member_refs: Vec<_> = mul_port_members.iter().collect();
    let mul_sym_tables = mul_witness
        .family_symbolic(&mul_member_refs, mul_records.len())
        .expect("mul symbolic");
    let build_mul_carriers = |relations: &[RecordRelation],
                              family_for_send: &PortFamily,
                              opened_map: &BTreeMap<Functional, usize>|
     -> Vec<Box<dyn HostedProver>> {
        relations
            .iter()
            .copied()
            .enumerate()
            .map(|(i, relation)| {
                Box::new(SymbolicPortCarrier {
                    relation,
                    family: Arc::clone(&mul_sym_tables.family),
                    member: i,
                    input: F128::zero(),
                    send: (i == 0).then(|| SyntheticPortSend {
                        family: family_for_send.clone(),
                        points: mul_points.clone(),
                        mirror: mul_mirror.clone(),
                        opened: opened_map.clone(),
                        tables: mul_sym_tables.tables.clone(),
                    }),
                }) as Box<dyn HostedProver>
            })
            .collect()
    };

    // Valid order passes; swapped relation order, wrong family identity, and out-of-bounds
    // `send.opened` are rejected by `CompactPortFamilyImage::lower`.
    let mul_sym_carriers =
        build_mul_carriers(&mul_port_rels, &mul_geom.family, &mul_sym_tables.opened);
    let mul_img = CompactPortFamilyImage::lower(
        &mul_sym_carriers,
        &port_group,
        &mul_port_rels,
        &mul_geom.family,
        mul_records.len(),
    )
    .expect("mul compact image");
    assert_eq!(mul_img.num_fields as usize, port_group.fields);
    // All-zero carriers require direct evaluation at x = 1 in every lane and record round.
    assert_eq!(mul_img.round_members.len(), total_port_vars);
    for round in &mul_img.round_members {
        assert_eq!(round.max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE, 0);
    }

    let mut swapped_rels = mul_port_rels.clone();
    swapped_rels.swap(0, 1);
    assert!(CompactPortFamilyImage::lower(
        &build_mul_carriers(&swapped_rels, &mul_geom.family, &mul_sym_tables.opened),
        &port_group,
        &mul_port_rels,
        &mul_geom.family,
        mul_records.len(),
    )
    .is_err());
    assert!(CompactPortFamilyImage::lower(
        &build_mul_carriers(&mul_port_rels, &inv_geom.family, &mul_sym_tables.opened),
        &port_group,
        &mul_port_rels,
        &mul_geom.family,
        mul_records.len(),
    )
    .is_err());
    let bad_opened: BTreeMap<Functional, usize> = mul_sym_tables
        .opened
        .keys()
        .map(|&k| (k, mul_sym_tables.tables.len() + 5))
        .collect();
    assert!(CompactPortFamilyImage::lower(
        &build_mul_carriers(&mul_port_rels, &mul_geom.family, &bad_opened),
        &port_group,
        &mul_port_rels,
        &mul_geom.family,
        mul_records.len(),
    )
    .is_err());

    #[cfg(feature = "test-utils")]
    {
        let mut mul_cpu = mul_witness.family(&mul_member_refs).expect("mul cpu");
        let port_challenges: Vec<F128> = (0..total_port_vars)
            .map(|r| f(307 + r as u128 * 17))
            .collect();
        let dev = port_plan
            .eval_host_mirror_for_test(&mul_sym_carriers, &port_challenges, Some(packet.fields()))
            .expect("mul host mirror");
        let mut cpu_claims: Vec<F128> = mul_cpu.provers.iter().map(|p| p.input_claim()).collect();
        for r in 0..total_port_vars {
            for (mi, prover) in mul_cpu.provers.iter_mut().enumerate() {
                let offset = total_port_vars - prover.num_rounds();
                let Some(local) = r.checked_sub(offset) else {
                    continue;
                };
                let prev = if local == 0 {
                    None
                } else {
                    Some(port_challenges[r - 1])
                };
                let poly = prover
                    .prove_round(prev, local, cpu_claims[mi])
                    .expect("mul cpu round");
                let deg = mul_group_degrees[mi][local];
                let coeffs = poly.coefficients();
                let mut expected_wire = Vec::with_capacity(deg + 1);
                for j in 0..=deg {
                    let from = if j == 0 {
                        0
                    } else if j == deg {
                        1
                    } else {
                        j + 1
                    };
                    expected_wire.push(coeffs.get(from).copied().unwrap_or_default());
                }
                assert_eq!(dev.rounds[mi][local], expected_wire);
                cpu_claims[mi] = poly.evaluate(port_challenges[r]);
            }
        }
        let last_ch = *port_challenges.last().expect("last");
        for prover in &mut mul_cpu.provers {
            if prover.num_rounds() > 0 {
                prover.finish_rounds(last_ch).expect("finish mul cpu");
            }
        }
        let HostedDeviceSpec::Port(cpu_sender) = mul_cpu.provers[0].device_spec().expect("spec")
        else {
            unreachable!();
        };
        let (lane_ch, _) = port_challenges.split_at(lane_bits);
        let end_reads =
            PortReads::compile(&mul_geom.family, &mul_points, lane_ch, Some(&mul_mirror))
                .expect("end reads");
        let end_fields = mul_geom
            .family
            .endpoint(&end_reads, &mul_points, lane_ch)
            .expect("end fields");
        assert_eq!(dev.outputs.len(), end_fields.len());
        for (i, field) in end_fields.iter().enumerate() {
            let (tbl, constant) = field
                .functionals
                .iter()
                .find_map(|(func, c)| Some((*mul_cpu.opened.get(func)?, *c)))
                .expect("opened");
            let opened = cpu_sender.kernel.table_endpoint(tbl).expect("mul endpoint");
            assert_eq!(dev.outputs[i], opened + constant);
        }
    }

    // Singleton port family (`inv_geom`, `records == 0`, `live == 1`, `prefix_slot == 1`).
    {
        let inv_lane_bits = inv_geom.family.lane_bits();
        assert_eq!(inv_geom.family.records, 0);
        let inv_port_addr_bits = inv_geom.family.bases[0].bits();
        let inv_port_id = identity(log_t, inv_port_addr_bits as u32);
        let inv_points = PortPoints {
            a_ram: a_ram[..inv_port_addr_bits].to_vec(),
            r_4: r_4.to_vec(),
            r_5: r_5.to_vec(),
            r_bit: r_bit.to_vec(),
            r_3: Some(r_3.to_vec()),
            straddle: None,
        };
        let inv_mirror: Vec<Vec<MirrorCoefficients>> = inv_geom
            .family
            .bases
            .iter()
            .map(|layout| {
                let n = MirrorCoefficients::draws(layout);
                MirrorCoefficients::split(layout, &vec![F128::one(); n]).expect("inv mc")
            })
            .collect();
        let inv_reads0 = PortReads::compile(
            &inv_geom.family,
            &inv_points,
            &vec![F128::zero(); inv_lane_bits],
            Some(&inv_mirror),
        )
        .expect("inv reads0");
        let inv_draws = FamilyDraws {
            tau: Vec::new(),
            eta: vec![f(227); inv_geom.family.lowering.ports()],
            mu: Some(mu),
            mu_prime: Some(mu_prime),
            mirror: inv_mirror.clone(),
            group: Vec::new(),
        };
        let inv_members = family_members(
            &inv_geom.family,
            &inv_reads0,
            &inv_draws,
            vfold,
            mul_port_fields,
        )
        .expect("inv members");
        let inv_degrees: Vec<Vec<usize>> =
            inv_members.iter().map(|m| m.check().degrees()).collect();
        let inv_rels: Vec<RecordRelation> =
            inv_members.iter().map(|m| m.check().relation()).collect();
        let inv_group = Group {
            family: Family::Port { id: inv_geom.id },
            degrees: inv_degrees.clone(),
            sender: 0,
            fields: pf.schedule().fields[1],
        };
        let mut inv_shape = Shape::new(log_t, 12, Vec::new());
        let id_ih = inv_shape.table::<u32>(4, 0..=10).expect("ih");
        let id_io = inv_shape.table::<u64>(8, 0..=10).expect("io");
        let id_id = inv_shape.table::<u64>(4, 0..=10).expect("id");
        let id_if = inv_shape.table::<u32>(2, 0..=10).expect("if");
        let inv_port_plan = PortProjectionPlan::declare(&mut inv_shape, inv_geom, &inv_group, 0, 1)
            .expect("inv port plan");
        let inv_ctx = test_context(&inv_shape);
        let inv_port_headers = [7u32 | (1u32 << 26), 0, 8, 0];
        let inv_port_fault = DeviceTable::from_host(&inv_ctx, id_if, &[0u32, 0]).expect("ipf");
        let inv_port_view = ResidentBigintPortView::from_history(
            inv_port_id,
            invocation,
            inv_class,
            FamilyHistory::Bigint {
                headers: DeviceTable::from_host(&inv_ctx, id_ih, &inv_port_headers).expect("ih"),
                old: DeviceTable::from_host(&inv_ctx, id_io, &inv_old).expect("io"),
                deltas: DeviceTable::from_host(&inv_ctx, id_id, &inv_deltas).expect("id"),
            },
            inv_port_fault,
        )
        .expect("ipv");
        inv_port_plan
            .bind_source(PortSourceBinding::Bigint {
                view: Box::new(inv_port_view),
                expected_identity: inv_port_id,
                expected_invocation: invocation,
                prefix: None,
            })
            .expect("bind inv source");

        let inv_writer = inv_class.ports().expect("inv ports").writer();
        let inv_records = vec![PortRecord {
            flavour: Some(0),
            cycle: (inv_port_headers[0] & 0x03ff_ffff) as usize,
            bases: vec![inv_port_headers[1] as usize, inv_port_headers[2] as usize],
            words: vec![(
                WordSource::Increment(inv_writer),
                Lanes::from(inv_deltas.as_slice()),
            )],
        }];
        let inv_weights = port_prefix.weights(inv_view.family_id()).expect("inv w");
        let inv_pushed_fn = |port: usize, view: PortView, row: usize| {
            let pt: Vec<F128> = (0..inv_lane_bits)
                .map(|b| f(((row >> b) & 1) as u128))
                .collect();
            inv_weights.evaluate(port, view, &pt).expect("inv pushed")
        };
        let inv_witness = PortWitness {
            family: &inv_geom.family,
            points: &inv_points,
            records: &inv_records,
            mirror: Some(&inv_mirror),
            pushed: &inv_pushed_fn,
        };
        let inv_member_refs: Vec<_> = inv_members.iter().collect();
        let inv_sym_tables = inv_witness
            .family_symbolic(&inv_member_refs, inv_records.len())
            .expect("inv symbolic");
        let inv_sym_carriers: Vec<Box<dyn HostedProver>> = inv_rels
            .iter()
            .copied()
            .enumerate()
            .map(|(i, relation)| {
                Box::new(SymbolicPortCarrier {
                    relation,
                    family: Arc::clone(&inv_sym_tables.family),
                    member: i,
                    input: F128::zero(),
                    send: (i == 0).then(|| SyntheticPortSend {
                        family: inv_geom.family.clone(),
                        points: inv_points.clone(),
                        mirror: inv_mirror.clone(),
                        opened: inv_sym_tables.opened.clone(),
                        tables: inv_sym_tables.tables.clone(),
                    }),
                }) as Box<dyn HostedProver>
            })
            .collect();
        let inv_img = CompactPortFamilyImage::lower(
            &inv_sym_carriers,
            &inv_group,
            &inv_rels,
            &inv_geom.family,
            inv_records.len(),
        )
        .expect("inv compact image");
        assert_eq!(inv_img.num_fields as usize, inv_group.fields);
        assert_eq!(inv_img.round_members.len(), inv_lane_bits);
        for round in &inv_img.round_members {
            assert_eq!(round.max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE, 0);
        }

        #[cfg(feature = "test-utils")]
        {
            let mut inv_cpu = inv_witness.family(&inv_member_refs).expect("inv cpu");
            let inv_ch: Vec<F128> = (0..inv_lane_bits)
                .map(|r| f(503 + r as u128 * 13))
                .collect();
            let dev = inv_port_plan
                .eval_host_mirror_for_test(&inv_sym_carriers, &inv_ch, Some(packet.fields()))
                .expect("inv host mirror");
            let mut inv_claims: Vec<F128> =
                inv_cpu.provers.iter().map(|p| p.input_claim()).collect();
            for (r, &ch) in inv_ch.iter().enumerate() {
                for (mi, prover) in inv_cpu.provers.iter_mut().enumerate() {
                    if prover.num_rounds() == 0 {
                        continue;
                    }
                    let offset = inv_lane_bits - prover.num_rounds();
                    let Some(local) = r.checked_sub(offset) else {
                        continue;
                    };
                    let prev = if local == 0 {
                        None
                    } else {
                        Some(inv_ch[r - 1])
                    };
                    let poly = prover
                        .prove_round(prev, local, inv_claims[mi])
                        .expect("inv cpu round");
                    let deg = inv_degrees[mi][local];
                    let coeffs = poly.coefficients();
                    let mut exp_wire = Vec::with_capacity(deg + 1);
                    for j in 0..=deg {
                        let from = if j == 0 {
                            0
                        } else if j == deg {
                            1
                        } else {
                            j + 1
                        };
                        exp_wire.push(coeffs.get(from).copied().unwrap_or_default());
                    }
                    assert_eq!(dev.rounds[mi][local], exp_wire);
                    inv_claims[mi] = poly.evaluate(ch);
                }
            }
            let last_inv = *inv_ch.last().expect("last inv");
            for prover in &mut inv_cpu.provers {
                if prover.num_rounds() > 0 {
                    prover.finish_rounds(last_inv).expect("finish inv cpu");
                }
            }
            let HostedDeviceSpec::Port(inv_sender) =
                inv_cpu.provers[0].device_spec().expect("inv spec")
            else {
                unreachable!();
            };
            let inv_end_reads =
                PortReads::compile(&inv_geom.family, &inv_points, &inv_ch, Some(&inv_mirror))
                    .expect("inv end reads");
            let inv_end_fields = inv_geom
                .family
                .endpoint(&inv_end_reads, &inv_points, &inv_ch)
                .expect("inv end fields");
            assert_eq!(dev.outputs.len(), inv_end_fields.len());
            for (i, field) in inv_end_fields.iter().enumerate() {
                let (tbl, constant) = field
                    .functionals
                    .iter()
                    .find_map(|(func, c)| Some((*inv_cpu.opened.get(func)?, *c)))
                    .expect("inv opened");
                let opened = inv_sender.kernel.table_endpoint(tbl).expect("inv endpoint");
                assert_eq!(dev.outputs[i], opened + constant);
            }
        }
    }
}
