use super::*;
use binary_jolt_verifier::stages::reduce::cycles::verify::Inputs;

#[test]
fn bytecode_batches_match_definitions_and_terminal_opening() {
    let f = Fixture::new();
    let proved = f.prove();
    let ProvedFixture {
        address,
        batch,
        inputs,
        input_points,
        proof,
        transcript: prover,
        opening_proof,
        rho,
    } = &proved;
    let (_, commitment) = f.transcript();
    let mut twin = recorded_fixture(b"rv64i-bytecode-batches");
    let state = retained(&commitment, &mut twin);
    let (mut transcript, ac) = f.after_address(address);
    let c = &ac.bytecode_read_address;
    let coefficients = [
        c.imm,
        c.fall_through_pc,
        c.pc_plus_imm,
        c.pc,
        c.variant,
        c.shift_kind,
        c.access_kind,
        c.key_kind,
        c.branch,
        c.rs1_ra,
        c.rs2_ra,
        c.rd_wa_read,
        c.rd_wa_write,
        c.store,
        c.entry,
        c.next,
    ];
    let mut h: [Vec<F128>; 5] = std::array::from_fn(|_| vec![F128::zero(); 64]);
    let mut r: [Vec<F128>; 5] = std::array::from_fn(|_| vec![F128::zero(); 64]);
    for (k, row) in f.witness.bytecode().rows().iter().enumerate() {
        for (u, value) in functions(
            f.witness.layout().configuration(),
            row,
            f.witness.bytecode().pc_at_index(k).unwrap(),
            &f.points,
        )
        .into_iter()
        .enumerate()
        {
            let group = match u {
                0..=8 => 0,
                9..=11 => 1,
                12..=13 => 2,
                14 => 3,
                _ => 4,
            };
            h[group][k] += coefficients[u] * value;
        }
    }
    for (j, bits) in f.witness.bits().iter().enumerate() {
        let k = f.witness.layout().bytecode_index(bits) as usize;
        for (g, weight) in cycle_weights(&f.points, j).into_iter().enumerate() {
            r[g][k] += weight;
        }
    }
    let sum: F128 = (0..5)
        .flat_map(|g| (0..64).map(move |k| (g, k)))
        .map(|(g, k)| h[g][k] * r[g][k])
        .sum();
    assert_eq!(
        f.batch
            .bytecode_read_address
            .input_claim(&f.inputs.bytecode_read_address, c)
            .unwrap(),
        sum + c.kappa
    );
    let a_bc = &address.output_points.bytecode_read_address.address_claim;
    let h_values: [F128; 5] = std::array::from_fn(|g| evaluate(h[g].clone(), a_bc));
    let terminal: F128 = (0..5)
        .map(|g| h_values[g] * evaluate(r[g].clone(), a_bc))
        .sum();
    assert_eq!(
        terminal,
        address.output_claims.bytecode_read_address.address_claim
    );
    let final_index = f
        .witness
        .bytecode()
        .grid()
        .index_of(f.witness.final_pc())
        .unwrap() as usize;
    let halt = evaluate(
        f.witness
            .bytecode()
            .rows()
            .iter()
            .map(|row| {
                F128::from_bytes_le_reduced(
                    &HaltSuccessor::row_value(row, f.statement.device.panic).to_le_bytes(),
                )
            })
            .collect(),
        a_bc,
    );
    let membership = c.kappa * eq_index(a_bc, final_index).unwrap() * halt;
    assert_eq!(
        f.batch
            .bytecode_read_address
            .expected_output(
                &f.input_points.bytecode_read_address,
                &address.output_claims.bytecode_read_address,
                &address.output_points.bytecode_read_address,
                c
            )
            .unwrap(),
        terminal + membership
    );
    assert_eq!(
        h_values,
        column_weights(
            &BytecodeWeights::new(&f.points, c).unwrap(),
            f.witness.bytecode(),
            a_bc,
        )
    );
    let (challenges, points) = proved
        .verify_terminal(inputs, &proof.output_claims, &mut transcript)
        .unwrap();
    batch.append_output_claims(&mut transcript, &proof.output_claims);
    assert_eq!(*rho, transcript.challenge_vector(8).unwrap());
    let cycle = &points.bits_reduction.columns[0];
    let columns = &proof.output_claims.bits_reduction.columns;
    for (y, value) in columns.iter().enumerate() {
        assert_eq!(
            *value,
            evaluate(
                f.witness.bits().iter().map(|row| bit(row, y)).collect(),
                cycle
            )
        );
    }
    let opening = BitsOpening {
        geometry: GEOMETRY,
        column_point: rho,
        row_point: cycle,
        columns,
    };
    TransparentBits::verify_opening(&(), state, &opening, opening_proof, &mut transcript).unwrap();
    assert_eq!(transcript.state(), prover.state());
    let checked = checked(
        &f.preprocessing,
        &f.statement,
        &f.witness,
        f.witness.final_pc(),
    );
    let mut stage_transcript = recorded_fixture(b"rv64i-bytecode-batches");
    let state = retained(&commitment, &mut stage_transcript);
    let bytecode_rounds = address.recorded.proof.clone();
    let (previous, _) = verify6a::verify_hosting_with_rounds(
        &checked,
        &BytecodeAddressValues {
            address_claim: address.output_claims.bytecode_read_address.address_claim,
            columns: Some(StaticColumns(
                address.output_claims.bytecode_read_address.columns.clone(),
            )),
        },
        RoundEvidence::Owned(&bytecode_rounds),
        &mut stage_transcript,
        verify6a::from_points(&checked, f.points.clone(), f.inputs.clone()).unwrap(),
        |_| Ok(Vec::new()),
    )
    .unwrap();
    assert_eq!(previous.bytecode_folds, h_values);
    let final_output = verify6b::verify_inputs(
        &BatchProof {
            rounds: proof.recorded.proof.clone(),
            values: BitsColumns(columns.clone()),
        },
        &mut stage_transcript,
        Inputs {
            batch: ReduceCyclesBatchSumchecks {
                bytecode_read_cycle: batch.bytecode_read_cycle.clone(),
                ram_ra_product: batch.ram_ra_product.clone(),
                bits_reduction: batch.bits_reduction.clone(),
                chunk_mirror: batch.chunk_mirror.clone(),
            },
            claims: inputs.clone(),
            points: input_points.clone(),
        },
    )
    .unwrap();
    assert_eq!(final_output.point, *cycle);
    let final_rho = stage_transcript.challenge_vector(8).unwrap();
    TransparentBits::verify_opening(
        &(),
        state,
        &BitsOpening {
            geometry: opening.geometry,
            column_point: &final_rho,
            row_point: &final_output.point,
            columns,
        },
        opening_proof,
        &mut stage_transcript,
    )
    .unwrap();
    assert_eq!(stage_transcript.state(), prover.state());
    let projected = batch.expand(columns).unwrap();
    assert_eq!(
        projected.bytecode_read_cycle,
        proof.output_claims.bytecode_read_cycle
    );
    assert_eq!(projected.ram_ra_product, proof.output_claims.ram_ra_product);
    let full: Vec<_> = rho.iter().chain(cycle).copied().collect();
    assert_eq!(
        opening.value(),
        evaluate(
            f.witness
                .bits()
                .iter()
                .flat_map(|r| (0..256).map(move |y| bit(r, y)))
                .collect(),
            &full
        )
    );
    let cycle_weight: Vec<_> = (0..32)
        .map(|j| {
            cycle_weights(&f.points, j)
                .into_iter()
                .zip(h_values)
                .map(|(e, h)| e * h)
                .sum()
        })
        .collect();
    let chunk_tables = |descriptors: &[Chunk], p: &[F128]| {
        let mut offset = 0;
        descriptors
            .iter()
            .map(|desc| {
                let end = offset + usize::from(desc.bits());
                let values = f
                    .witness
                    .bits()
                    .iter()
                    .map(|row| chunk_value(*desc, &p[offset..end], row))
                    .collect::<Vec<_>>();
                offset = end;
                values
            })
            .collect::<Vec<_>>()
    };
    let bc_tables = chunk_tables(f.witness.layout().bytecode_ra(), a_bc);
    let bc_sum: F128 = (0..32)
        .map(|j| cycle_weight[j] * bc_tables.iter().map(|v| v[j]).product::<F128>())
        .sum();
    assert_eq!(
        batch
            .bytecode_read_cycle
            .input_claim(&inputs.bytecode_read_cycle, &challenges.bytecode_read_cycle)
            .unwrap(),
        bc_sum
    );
    let bc_terminal = evaluate(cycle_weight, cycle)
        * bc_tables
            .iter()
            .map(|v| evaluate(v.clone(), cycle))
            .product::<F128>();
    assert_eq!(
        batch
            .bytecode_read_cycle
            .expected_output(
                &input_points.bytecode_read_cycle,
                &proof.output_claims.bytecode_read_cycle,
                &points.bytecode_read_cycle,
                &challenges.bytecode_read_cycle
            )
            .unwrap(),
        bc_terminal
    );
    let ram_tables = chunk_tables(f.witness.layout().ram_ra(), &f.a_ram);
    let rc = &challenges.ram_ra_product;
    let ram_weights: Vec<_> = (0..32)
        .map(|j| {
            rc.read * eq_index(&f.points.r_4, j).unwrap()
                + rc.val * eq_index(&f.points.r_5, j).unwrap()
        })
        .collect();
    let ram_sum: F128 = (0..32)
        .map(|j| ram_weights[j] * ram_tables.iter().map(|v| v[j]).product::<F128>())
        .sum();
    assert_eq!(
        batch
            .ram_ra_product
            .input_claim(&inputs.ram_ra_product, rc)
            .unwrap(),
        ram_sum
    );
    let ram_terminal = evaluate(ram_weights, cycle)
        * ram_tables
            .iter()
            .map(|v| evaluate(v.clone(), cycle))
            .product::<F128>();
    assert_eq!(
        batch
            .ram_ra_product
            .expected_output(
                &input_points.ram_ra_product,
                &proof.output_claims.ram_ra_product,
                &points.ram_ra_product,
                rc
            )
            .unwrap(),
        ram_terminal
    );
    let c = &challenges.bits_reduction;
    let coefficients = [
        c.variant_bits,
        c.pos_ra_0,
        c.pos_ra_1,
        c.should_branch,
        c.inc,
    ];
    let mut reduction_terminal = F128::zero();
    let mut reduction_sum = F128::zero();
    let constants = definitions(f.witness.layout(), &f.x, &[0; 4]);
    for y in 0..256 {
        let mut unit = [0; 4];
        unit[y / 64] = 1_u64 << (y % 64);
        let l = definitions(f.witness.layout(), &f.x, &unit);
        let weights: Vec<F128> = (0..32)
            .map(|j| {
                (0..5)
                    .map(|u| {
                        coefficients[u]
                            * (l[u] + constants[u])
                            * eq_index(if u == 4 { &f.points.r_5 } else { &f.points.r_3 }, j)
                                .unwrap()
                    })
                    .sum()
            })
            .collect();
        reduction_sum += weights
            .iter()
            .zip(f.witness.bits().iter())
            .map(|(w, row)| *w * bit(row, y))
            .sum::<F128>();
        reduction_terminal += evaluate(weights, cycle) * columns[y];
    }
    assert_eq!(
        batch
            .bits_reduction
            .input_claim(&inputs.bits_reduction, c)
            .unwrap(),
        reduction_sum
    );
    assert_eq!(
        batch
            .bits_reduction
            .expected_output(
                &input_points.bits_reduction,
                &proof.output_claims.bits_reduction,
                &points.bits_reduction,
                c
            )
            .unwrap(),
        reduction_terminal
    );
}
