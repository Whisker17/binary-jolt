use super::*;

#[test]
fn bytecode_batches_reject_each_input_public_pc_and_terminal_column() {
    let f = Fixture::new();
    let proved = f.prove();
    let ProvedFixture {
        address,
        batch,
        inputs,
        proof,
        ..
    } = &proved;
    let (entry_pc, final_pc) = (
        f.preprocessing.program().metadata().entry_pc,
        f.witness.final_pc(),
    );
    for (entry, halt) in [(entry_pc + 4, final_pc), (entry_pc, final_pc - 4)] {
        let shifted = preprocessing(
            f.witness.bytecode(),
            f.preprocessing.image(),
            ProgramMode::Committed,
            entry,
        );
        let altered = f.altered_batch(&shifted, &f.statement, halt);
        assert!(f.verify_address(&altered, &f.inputs, address).is_err());
    }
    for u in 0..15 {
        let mut changed = f.inputs.clone();
        let v = &mut changed.bytecode_read_address;
        let cells = [
            &mut v.imm,
            &mut v.fall_through_pc,
            &mut v.pc_plus_imm,
            &mut v.pc,
            &mut v.next_pc,
            &mut v.variant,
            &mut v.shift_kind,
            &mut v.access_kind,
            &mut v.key_kind,
            &mut v.branch,
            &mut v.rs1_ra,
            &mut v.rs2_ra,
            &mut v.rd_wa_read,
            &mut v.rd_wa_write,
            &mut v.store,
        ];
        *cells.into_iter().nth(u).unwrap() += F128::one();
        assert!(f.verify_address(&f.batch, &changed, address).is_err());
    }
    let (verifier, _) = f.after_address(address);
    for y in 0..256 {
        let mut transcript = verifier.fork();
        let mut columns = proof.output_claims.bits_reduction.columns.clone();
        columns[y] += F128::one();
        let outputs = batch.expand(&columns).unwrap();
        if proved
            .verify_terminal(inputs, &outputs, &mut transcript)
            .is_ok()
        {
            batch.append_output_claims(&mut transcript, &outputs);
            let rho = transcript.challenge_vector(8).unwrap();
            assert!(!f.opens(&proved, &rho, &columns, &mut transcript));
        }
    }
    for length in [255, 257] {
        assert!(batch.expand(&vec![F128::zero(); length]).is_err());
    }
    for u in 0..8 {
        let mut changed = inputs.clone();
        let cells = [
            &mut changed.bits_reduction.variant_bits,
            &mut changed.bits_reduction.pos_ra_0,
            &mut changed.bits_reduction.pos_ra_1,
            &mut changed.bits_reduction.should_branch,
            &mut changed.bits_reduction.inc,
            &mut changed.ram_ra_product.ram_ra_read,
            &mut changed.ram_ra_product.ram_ra_val,
            &mut changed.bytecode_read_cycle.address_claim,
        ];
        *cells.into_iter().nth(u).unwrap() += F128::one();
        assert!(proved
            .verify_terminal(&changed, &proof.output_claims, &mut verifier.fork())
            .is_err());
    }
}

/// With the transcript unchanged, the opposite panic bit read only by the halt
/// check fails the committed predicate `H_Π` and the public halt check.
#[test]
fn halt_check_alone_rejects_the_opposite_panic_bit() {
    let f = Fixture::new();
    let ProvedFixture { address, .. } = f.prove();
    let final_pc = f.witness.final_pc();
    let mut flipped = f.statement.clone();
    flipped.device.panic ^= true;
    let altered = f.altered_batch(&f.preprocessing, &flipped, final_pc);
    assert_eq!(
        altered.bytecode_read_address.halt(),
        Some(flipped.device.panic)
    );
    let error = f
        .verify_address(&altered, &f.inputs, &address)
        .err()
        .unwrap();
    assert!(
        matches!(
            error,
            BinaryJoltVerifierError::TerminalMismatch {
                batch: "memory.bytecode"
            }
        ),
        "{error:?}"
    );

    let public = preprocessing(
        f.witness.bytecode(),
        f.preprocessing.image(),
        ProgramMode::Public,
        f.preprocessing.program().metadata().entry_pc,
    );
    for statement in [&f.statement, &flipped] {
        let result = verify6a::check_public_halt(
            &checked(&public, statement, &f.witness, final_pc),
            &f.altered_batch(&public, statement, final_pc),
        );
        if statement.device.panic == f.statement.device.panic {
            result.unwrap();
        } else {
            assert!(
                matches!(
                    result,
                    Err(BinaryJoltVerifierError::FinalPcNotHalt { final_pc: found })
                        if found == final_pc
                ),
                "{result:?}"
            );
        }
    }
}

#[test]
fn reduce_cycles_rejects_column_point_drawn_before_column_absorption() {
    let f = Fixture::new();
    let proved = f.prove();
    let ProvedFixture {
        address,
        batch,
        inputs,
        proof,
        ..
    } = &proved;
    let (mut early, _) = f.after_address(address);
    let _ = proved
        .verify_terminal(inputs, &proof.output_claims, &mut early)
        .unwrap();
    let mut correct = early.fork();
    let early_rho = early.challenge_vector(8).unwrap();
    batch.append_output_claims(&mut correct, &proof.output_claims);
    let rho = correct.challenge_vector(8).unwrap();
    assert_ne!(early_rho, rho);
    // A degree-one difference can vanish at a premature opening point.
    let delta: Vec<F128> = (0..256)
        .map(|y| F128::from_u64((y & 1) as u64) + early_rho[0])
        .collect();
    assert_eq!(evaluate(delta.clone(), &early_rho), F128::zero());
    assert_ne!(evaluate(delta.clone(), &rho), F128::zero());
    let columns = &proof.output_claims.bits_reduction.columns;
    let columns: Vec<_> = columns.iter().zip(delta).map(|(c, d)| *c + d).collect();
    assert!(!f.opens(&proved, &rho, &columns, &mut correct));
}

#[test]
fn memory_bytecode_and_reduce_cycles_schedule_matches_reference_layout_literals() {
    for (a, degree) in [(20, 6), (23, 7)] {
        let layout = Layout::new(20, a, 0).unwrap();
        let p = BytecodeReadPoints {
            r_bit: vec![F128::zero(); 6],
            q_variant: vec![F128::zero(); 6],
            q_shift: vec![F128::zero(); 3],
            q_access: vec![F128::zero(); 4],
            q_key: vec![F128::zero(); 3],
            a_reg: vec![F128::zero(); 5],
            r_3: vec![F128::zero(); 22],
            r_4: vec![F128::zero(); 22],
            r_5: vec![F128::zero(); 22],
        };
        let address = VerifierMemoryBytecodeBatch::<F128>::for_geometry(22, &layout)
            .unwrap()
            .bytecode_read_address;
        assert_eq!((address.rounds(), address.degree()), (20, 2));
        let cycle = BytecodeReadCycle::new(
            &layout,
            [F128::zero(); 5],
            vec![F128::zero(); 20],
            p.r_3.clone(),
            p.r_4.clone(),
            p.r_5.clone(),
        )
        .unwrap();
        let ram = RamRaProduct::new(&layout, vec![F128::zero(); a], p.r_4, p.r_5).unwrap();
        let reduction = BitsReduction::new(
            &layout,
            vec![F128::zero(); 22],
            vec![F128::zero(); 22],
            vec![F128::zero(); 17],
        )
        .unwrap();
        let mirror = ReduceCyclesBatchSumchecks::<F128>::for_geometry(22, &layout)
            .unwrap()
            .chunk_mirror;
        let batch = ReduceCyclesBatchSumchecks {
            bytecode_read_cycle: cycle,
            ram_ra_product: ram,
            bits_reduction: reduction,
            chunk_mirror: mirror,
        };
        assert_eq!(batch.bytecode_read_cycle.rounds(), 22);
        assert_eq!(batch.ram_ra_product.rounds(), 22);
        assert_eq!(batch.bits_reduction.rounds(), 22);
        assert_eq!(batch.bytecode_read_cycle.degree(), 6);
        assert_eq!(batch.ram_ra_product.degree(), degree);
        assert_eq!(batch.bits_reduction.degree(), 2);
        assert_eq!(batch.chunk_mirror.degree(), 3);
        for offset in [
            batch.bytecode_read_cycle.instance_point_offset(22),
            batch.ram_ra_product.instance_point_offset(22),
            batch.bits_reduction.instance_point_offset(22),
            batch.chunk_mirror.instance_point_offset(22),
        ] {
            assert_eq!(offset.unwrap(), 0);
        }
        let inputs = ReduceCyclesBatchInputClaims {
            bytecode_read_cycle: BytecodeReadCycleInputClaims::default(),
            ram_ra_product: RamRaProductInputClaims::default(),
            bits_reduction: BitsReductionInputClaims::default(),
            chunk_mirror: ChunkMirrorInputClaims::default(),
        };
        let mut transcript = recorded_fixture(b"stage6-schedule");
        let challenges = batch.draw_challenges(&mut transcript).unwrap();
        let (prelude, _) = batch
            .begin_batch(
                &inputs,
                &challenges,
                &mut ClaimRecorder::derived_inputs(),
                &mut transcript,
            )
            .unwrap();
        assert!(prelude.degree_schedule().degrees().eq([degree; 22]));
        assert_eq!(
            prelude
                .members
                .iter()
                .map(|m| m.windows.as_slice())
                .collect::<Vec<_>>(),
            [&[(0, 22)][..]; 4]
        );
        let output = batch.expand(&vec![F128::zero(); 256]).unwrap();
        assert_eq!(batch.opening_values(&output).len(), 256);
    }
}

#[test]
fn parallel_bytecode_tables_preserve_literal_pc_bits_and_padding() {
    let (_, _, witness) = support::counting_loop();
    let layout = Layout::new(
        14,
        witness.layout().log_K_ram(),
        witness.layout().lowest_address(),
    )
    .unwrap();
    let program: Vec<_> = (0..8193)
        .map(|row| (RAM_START_ADDRESS + 4 * row, support::asm::jal(0, 0)))
        .collect();
    let bytecode = Arc::new(support::harness::bytecode(&program, &layout));
    let mut x = vec![F128::zero(); 17];
    x[1] = F128::one();
    let points =
        BytecodeReadPoints::new(&x, vec![F128::zero(); 5], vec![], vec![], vec![]).unwrap();
    let relation = relation(&bytecode, points, [RAM_START_ADDRESS; 2]);
    let challenges = BytecodeReadAddressChallenges {
        straddle: None,
        imm: F128::zero(),
        fall_through_pc: F128::zero(),
        pc_plus_imm: F128::zero(),
        pc: F128::one(),
        variant: F128::zero(),
        shift_kind: F128::zero(),
        access_kind: F128::zero(),
        key_kind: F128::zero(),
        branch: F128::zero(),
        rs1_ra: F128::from_raw(3),
        rs2_ra: F128::zero(),
        rd_wa_read: F128::zero(),
        rd_wa_write: F128::from_raw(5),
        store: F128::zero(),
        entry: F128::from_raw(7),
        next: F128::from_raw(11),
        kappa: F128::from_raw(13),
        exit: None,
        family: Vec::new(),
        capture: None,
    };
    for threads in [1, 12] {
        let parts = run_in_pool(threads, || {
            bytecode_tables(&bytecode, &relation, &challenges)
        })
        .unwrap();
        for (index, (row, values)) in bytecode
            .rows()
            .iter()
            .zip((0..16384).map(|index| parts.each_ref().map(|table| table[index])))
            .enumerate()
        {
            if row.variant.is_none() {
                let pc_bit =
                    F128::from_u64(Stride::FULL.slots(bytecode.pc_at_index(index).unwrap()) & 1);
                assert_eq!(values, [pc_bit, F128::zero(), F128::zero(), pc_bit]);
            } else {
                assert_eq!(
                    values,
                    [
                        F128::from_u64(Stride::FULL.slots(row.pc) & 1),
                        F128::from_raw(3),
                        F128::from_raw(5),
                        F128::from_u64(Stride::FULL.slots(row.pc) & 1)
                    ]
                );
            }
        }
    }
}

#[test]
fn parallel_cycle_tables_preserve_literal_entry_shift_and_repeated_fetches() {
    let (_, _, source) = support::counting_loop();
    let layout = Layout::new(
        3,
        source.layout().log_K_ram(),
        source.layout().lowest_address(),
    )
    .unwrap();
    let program: Vec<_> = (0..4)
        .map(|row| (RAM_START_ADDRESS + 4 * row, support::asm::jal(0, 0)))
        .collect();
    let bytecode = Arc::new(support::harness::bytecode(&program, &layout));
    let mut bits = vec![[0; 4]; 8192];
    for (cycle, index) in [(0, 1), (4096, 2), (4097, 2), (8191, 3)] {
        layout
            .write_bytecode_index(&mut bits[cycle], index)
            .unwrap();
    }
    let witness = BinaryJoltWitness::from_bits(
        layout,
        StaticBytecode::new(bytecode).unwrap(),
        bits.into(),
        Vec::new(),
        RAM_START_ADDRESS,
    )
    .unwrap();
    let mut state = BinaryProofState::for_witness(narrow(&witness)).unwrap();
    let _ = state.prepare_source().unwrap();
    let plan = state.source_mut().plan().unwrap();
    let entry = cube(0, 13);
    let cycle_tables = |relation: &BytecodeReadAddress<F128>| {
        let points = relation.public_points();
        [
            RowWeight::Eq(&points.r_3),
            RowWeight::Eq(&points.r_4),
            RowWeight::Eq(&points.r_5),
            RowWeight::Eq(&entry),
            RowWeight::Next(&points.r_3),
        ]
        .map(|weight| row_weights(&plan, weight).unwrap())
    };
    for threads in [1, 12] {
        for selected in [0, 4096, 8191] {
            let points = BytecodeReadPoints::new(
                &vec![F128::zero(); 17],
                vec![F128::zero(); 5],
                cube(selected, 13),
                cube(0, 13),
                cube(8191, 13),
            )
            .unwrap();
            let relation = relation(witness.bytecode(), points, [RAM_START_ADDRESS; 2]);
            let tables = run_in_pool(threads, || cycle_tables(&relation));
            for (column, table) in tables.iter().enumerate() {
                assert_eq!(table.len(), 8);
                for (row, &value) in table.iter().enumerate() {
                    let selected_row = match column {
                        0 => Some(match selected {
                            0 => 1,
                            4096 => 2,
                            8191 => 3,
                            _ => unreachable!(),
                        }),
                        1 | 3 => Some(1),
                        2 => Some(3),
                        4 => match selected {
                            0 => Some(0),
                            4096 => Some(2),
                            8191 => None,
                            _ => unreachable!(),
                        },
                        _ => unreachable!(),
                    };
                    assert_eq!(value, F128::from_u64(u64::from(selected_row == Some(row))));
                }
            }
        }
        let mut r3 = cube(4096, 13);
        r3[0] = F128::from_raw(2);
        let points = BytecodeReadPoints::new(
            &vec![F128::zero(); 17],
            vec![F128::zero(); 5],
            r3,
            cube(0, 13),
            cube(8191, 13),
        )
        .unwrap();
        let relation = relation(witness.bytecode(), points, [RAM_START_ADDRESS; 2]);
        let tables = run_in_pool(threads, || cycle_tables(&relation));
        assert_eq!(tables[0], [0, 0, 1, 0, 0, 0, 0, 0].map(F128::from_raw));
        assert_eq!(tables[4], [2, 0, 3, 0, 0, 0, 0, 0].map(F128::from_raw));
    }
}

#[test]
fn bytecode_row_parts_keep_pc_unscaled_even_with_zero_challenges() {
    let fixture = Fixture::new();
    let mut rng = StdRng::seed_from_u64(0x641a);
    for (entry, next) in [(true, false), (false, true), (true, true), (false, false)] {
        let mut challenges = fixture
            .batch
            .draw_challenges(&mut recorded_fixture(b"row-parts"))
            .unwrap()
            .bytecode_read_address;
        if entry {
            challenges.entry = F128::zero();
        }
        if next {
            challenges.next = F128::zero();
        }
        let relation = &fixture.batch.bytecode_read_address;
        let weights = BytecodeWeights::new(&fixture.points, &challenges).unwrap();
        let tables = bytecode_tables(fixture.witness.bytecode(), relation, &challenges).unwrap();
        for (index, row) in fixture.witness.bytecode().rows().iter().enumerate() {
            let geometric_pc = fixture.witness.bytecode().pc_at_index(index).unwrap();
            let parts = weights.row_parts(row, geometric_pc).unwrap();
            assert_eq!(parts, tables.each_ref().map(|table| table[index]));
            if row.variant.is_none() {
                assert_eq!(parts[1..3], [F128::zero(); 2]);
                assert_eq!(
                    parts[0],
                    challenges.fall_through_pc
                        * lift(Stride::FULL.next(geometric_pc), &fixture.points.r_bit)
                        + challenges.pc * lift(geometric_pc, &fixture.points.r_bit)
                );
            }
            let [router, read, val, pc] = parts;
            assert_eq!(
                weights.row(row, geometric_pc).unwrap(),
                [
                    router,
                    read,
                    val,
                    challenges.entry * pc,
                    challenges.next * pc
                ]
            );
            assert_eq!(pc, lift(geometric_pc, &fixture.points.r_bit));
        }
        let address = point(&mut rng, fixture.witness.bytecode().log_K());
        let folded = column_weights(&weights, fixture.witness.bytecode(), &address);
        let parts = tables.map(|table| evaluate(table, &address));
        assert_eq!(
            folded,
            [
                parts[0],
                parts[1],
                parts[2],
                challenges.entry * parts[3],
                challenges.next * parts[3]
            ]
        );
    }
}

#[test]
fn public_bytecode_tables_reject_mismatched_configurations() {
    let fixture = Fixture::new();
    let challenges = fixture
        .batch
        .draw_challenges(&mut recorded_fixture(b"configured-bytecode-rejection"))
        .unwrap()
        .bytecode_read_address;
    // Points of the right register width, so only the configuration rejects.
    let relation_for = |bytecode: &Bytecode, configuration: Configuration| {
        let mut points = fixture.points.clone();
        points
            .a_reg
            .resize(configuration.log_register_count(), F128::zero());
        BytecodeReadAddress::new(
            bytecode.pc_base(),
            bytecode.log_K(),
            points,
            RAM_START_ADDRESS,
            RAM_START_ADDRESS,
            configuration,
            bytecode.extent(),
        )
    };
    let native = support::harness::bytecode(
        &[(RAM_START_ADDRESS, support::asm::add(3, 1, 2))],
        &Layout::new_with_configuration(11, 6, 0, Configuration::RV64I).unwrap(),
    );
    let relation = relation_for(&native, Configuration::RV64I).unwrap();
    for configuration in Configuration::ALL {
        if configuration == Configuration::RV64I {
            continue;
        }
        let layout = Layout::new_with_configuration(11, 6, 0, configuration).unwrap();
        let bytecode =
            support::harness::bytecode(&[(RAM_START_ADDRESS, support::asm::add(3, 1, 2))], &layout);
        assert!(relation_for(&bytecode, bytecode.configuration()).is_ok());
        assert!(matches!(
            bytecode_tables(&bytecode, &relation, &challenges),
            Err(KernelError::Backend { source })
                if source.downcast_ref::<PointsError>()
                    == Some(&PointsError::BytecodeConfiguration { configuration })
        ));
    }
}

#[test]
fn public_bytecode_tables_match_canonical_rows_across_the_parallel_boundary() {
    let fixture = Fixture::new();
    let instructions = [
        Some(support::asm::addi(7, 11, -19)),
        Some(support::asm::sll(13, 17, 23)),
        Some(support::asm::sd(29, 31, 24)),
        Some(support::asm::slt(3, 5, 9)),
        Some(support::asm::bne(19, 21, 8)),
        None,
    ];
    let challenges = fixture
        .batch
        .draw_challenges(&mut recorded_fixture(b"public-tables-parallel-boundary"))
        .unwrap()
        .bytecode_read_address;
    for log_k in [12, 14] {
        let layout = Layout::new(
            log_k,
            fixture.witness.layout().log_K_ram(),
            fixture.witness.layout().lowest_address(),
        )
        .unwrap();
        let program: Vec<_> = (0..=(1 << (log_k - 1)))
            .filter_map(|index| {
                let word = instructions[index % instructions.len()]?;
                Some((RAM_START_ADDRESS + 4 * index as u64, word))
            })
            .collect();
        let bytecode = Arc::new(support::harness::bytecode(&program, &layout));
        let pcs = [
            fixture.preprocessing.program().metadata().entry_pc,
            fixture.witness.final_pc(),
        ];
        let relation = relation(&bytecode, fixture.points.clone(), pcs);
        let weights = relation.public_weights(&challenges).unwrap();
        let expected: Vec<_> = bytecode
            .rows()
            .iter()
            .enumerate()
            .map(|(index, row)| {
                weights
                    .row(row, bytecode.pc_at_index(index).unwrap())
                    .unwrap()
            })
            .collect();
        assert!(bytecode.rows()[..bytecode.extent() as usize]
            .iter()
            .any(|row| row.variant.is_none()));
        let address: Vec<_> = (0..log_k)
            .map(|bit| F128::from_raw(3 + bit as u128))
            .collect();
        let expected_fold: [F128; 5] = std::array::from_fn(|column| {
            evaluate(expected.iter().map(|row| row[column]).collect(), &address)
        });
        for threads in [1, 12] {
            let parts = run_in_pool(threads, || {
                assert_eq!(column_weights(&weights, &bytecode, &address), expected_fold);
                bytecode_tables(&bytecode, &relation, &challenges).unwrap()
            });
            for (index, row) in bytecode.rows().iter().enumerate() {
                let values = parts.each_ref().map(|table| table[index]);
                assert_eq!(weights.fold_pc(values), expected[index]);
                if row.variant.is_none() {
                    let pc = bytecode.pc_at_index(index).unwrap();
                    assert_eq!(
                        values,
                        [
                            challenges.fall_through_pc
                                * lift(Stride::FULL.next(pc), &fixture.points.r_bit)
                                + challenges.pc * lift(pc, &fixture.points.r_bit),
                            F128::zero(),
                            F128::zero(),
                            lift(pc, &fixture.points.r_bit),
                        ]
                    );
                }
            }
        }
    }

    let mut rng = StdRng::seed_from_u64(0x256c);
    for log_rows in [0, 1, 3, 13] {
        let address = point(&mut rng, log_rows);
        let rows: Vec<BitsRow> = (0..1 << log_rows)
            .map(|index| {
                std::array::from_fn(|word| match (index / 4 + word) % 3 {
                    0 => rng.gen(),
                    1 => 1 << (index % 64),
                    _ => u64::MAX,
                })
            })
            .collect();
        let expected: [F128; 256] = std::array::from_fn(|column| {
            evaluate(
                rows.iter()
                    .map(|row| F128::from_u64(row[column / 64] >> (column % 64) & 1))
                    .collect(),
                &address,
            )
        });
        for threads in [1, 12] {
            assert_eq!(
                run_in_pool(threads, || packed_columns(&rows, &address)).unwrap(),
                expected
            );
        }
    }
}
