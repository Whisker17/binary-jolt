//! Batch-local contracts for read checking and the final public RAM interval.

use super::read_checking_support::{basis, point, word, Fixture};
use crate::support;
use binary_jolt_prover::plane::{BinaryJoltPlane, BinaryWitnessView};
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::StageProver;
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_prover::{plane::BinaryJoltWitness, stages::memory::read::MemoryReadBatchKernels};
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::ids::{
    DerivedId, OpeningId, OutputCheckDerived, ReadCheckingDerived, RelationId, VirtualPolynomial,
};
use binary_jolt_verifier::stages::memory::read::verify as memory_read_verify;
use binary_jolt_verifier::stages::memory::read::{
    ram_output_check::RamOutputCheck, ram_read_checking::RamReadChecking,
    registers_read_checking::RegistersReadChecking,
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::{
    claims::{
        ram::read_checking::RamReadCheckingInputClaims,
        registers_read_checking::RegistersReadCheckingInputClaims,
    },
    points::to_high_to_low,
    proof::BatchProof,
    public::io::{io_mask, val_io},
    stages::memory::read::verify::{
        MemoryReadBatchChallenges, MemoryReadBatchInputClaims,
        MemoryReadBatchSumchecks as VerifierMemoryReadBatchSumchecks,
    },
};
use jolt_field::{Field, One, Ring, Zero, F128};
use jolt_kernels::reference::naive::NaiveSumcheckProver;
use jolt_kernels::KernelContext;
use jolt_kernels::{KernelError, PrepareKernelWithPlane, ProverInputs, SumcheckKernel};
use jolt_poly::{BindingOrder, Polynomial};
use jolt_program::preprocess::PublicIoMemory;
use jolt_sumcheck::SequentialRounds;
use jolt_transcript::FieldTranscript;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rand::{rngs::StdRng, SeedableRng};
use std::{collections::BTreeMap, sync::Arc};
use support::narrow;

pub(super) fn evaluate(table: &[F128], point: &[F128]) -> F128 {
    Polynomial::new(table.to_vec()).evaluate(&to_high_to_low(point))
}

struct Tables {
    selectors: [Vec<F128>; 3],
    registers: Vec<F128>,
    ram_ra: Vec<F128>,
    ram: Vec<F128>,
    final_ram: Vec<F128>,
    public: Vec<F128>,
    mask: Vec<F128>,
}
impl Tables {
    fn replay(witness: &BinaryJoltWitness, bit: &[F128], io: &PublicIoMemory) -> Self {
        let count = 1 << witness.layout().log_K_ram();
        let mut registers = [0; 32];
        let mut ram: BTreeMap<_, _> = witness.initial_ram().iter().copied().collect();
        let mut tables = Self {
            selectors: std::array::from_fn(|_| Vec::new()),
            registers: Vec::new(),
            ram_ra: Vec::new(),
            ram: Vec::new(),
            final_ram: Vec::new(),
            public: vec![F128::zero(); count],
            mask: vec![F128::zero(); count],
        };
        for (j, bits) in witness.bits().iter().enumerate() {
            let row = &witness.bytecode().rows()[witness.layout().bytecode_index(bits) as usize];
            let words = witness.cycle_words(j).unwrap();
            let base = support::replay::base_words(
                witness.layout(),
                row,
                bits,
                &registers,
                &ram,
                words.next_pc,
            );
            assert_eq!(words.rs1_value, base.rs1_value);
            assert_eq!(words.rs2_value, base.rs2_value);
            assert_eq!(words.rd_pre_value, registers[usize::from(row.rd)]);
            assert_eq!(words.ram_read_value, base.ram_read_value);
            for (selector, selected) in tables.selectors.iter_mut().zip([row.rs1, row.rs2, row.rd])
            {
                selector
                    .extend((0..32).map(|k| F128::from_u64(u64::from(k == usize::from(selected)))));
            }
            tables
                .registers
                .extend(registers.iter().map(|w| word(*w, bit)));
            let selected = witness.layout().ram_index(bits);
            for k in 0..count {
                tables
                    .ram_ra
                    .push(F128::from_u64(u64::from(k as u64 == selected)));
                tables
                    .ram
                    .push(word(ram.get(&(k as u64)).copied().unwrap_or(0), bit));
            }
            if row.variant.unwrap().is_store() {
                *ram.entry(selected).or_default() ^= witness.layout().inc(bits);
            } else {
                registers[usize::from(row.rd)] = base.rd_write_value;
            }
        }
        tables.final_ram = (0..count)
            .map(|k| word(ram.get(&(k as u64)).copied().unwrap_or(0), bit))
            .collect();
        for segment in &io.segments {
            for (offset, value) in segment.words.iter().enumerate() {
                tables.public[segment.start_index as usize + offset] = word(*value, bit);
            }
        }
        for k in io.io_mask_start..io.io_mask_end {
            tables.mask[k as usize] = F128::one();
        }
        tables
    }
    fn sums(&self, tau: &[F128], r3: &[F128], c: &MemoryReadBatchChallenges<F128>) -> [F128; 3] {
        let coefficients = [
            c.registers_read_checking.rs1,
            c.registers_read_checking.rs2,
            c.registers_read_checking.rd,
        ];
        let registers = self
            .registers
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let selector: F128 = self
                    .selectors
                    .iter()
                    .zip(coefficients)
                    .map(|(table, coefficient)| coefficient * table[index])
                    .sum();
                basis(r3, index / 32) * selector * *value
            })
            .sum();
        let count = self.final_ram.len();
        let ram = self
            .ram
            .iter()
            .zip(&self.ram_ra)
            .enumerate()
            .map(|(index, (value, selector))| basis(r3, index / count) * *selector * *value)
            .sum();
        let output = (0..count)
            .map(|k| basis(tau, k) * self.mask[k] * (self.final_ram[k] + self.public[k]))
            .sum();
        [registers, ram, output]
    }
}

/// `eq(r_3, j)` repeated over the `width` addresses of each cycle.
fn cycle_weights(r3: &[F128], width: usize) -> Vec<F128> {
    (0..1 << r3.len())
        .flat_map(|j| std::iter::repeat_n(basis(r3, j), width))
        .collect()
}

// keep: (c) claims equal the replayed cube sums, and every wire value, opening
// point and output expression equals the replayed tables at the endpoint,
// across trace chunks and a zero cycle coordinate
#[test]
fn memory_read_proves_the_replayed_state_and_cube_definitions() {
    for log_t in [4, 13] {
        let mut fixture = Fixture::new(log_t);
        if log_t == 13 {
            fixture.r3[0] = F128::zero();
        }
        let (proof, prover_transcript) = fixture.prove(&fixture.witness).unwrap();
        let (batch, challenges, _) = fixture.batch(&fixture.statement);
        let wire = BatchProof {
            rounds: proof.recorded.proof,
            values: proof.output_claims.into_wire(),
        };
        let checked = CheckedInputs::of_statement(
            &fixture.preprocessing,
            &fixture.statement,
            fixture.witness.trace_exponent().unwrap(),
            6,
            fixture.witness.final_pc(),
        )
        .unwrap();
        let mut transcript = recorded_fixture(b"rv64i-stage4-fixture");
        let replay_batch = VerifierMemoryReadBatchSumchecks::new(
            checked.layout(),
            fixture.bit.clone(),
            fixture.r3.clone(),
            Arc::clone(checked.shared_io()),
            transcript
                .challenge_vector(checked.layout().log_K_ram())
                .unwrap(),
        )
        .unwrap();
        let inputs = fixture.inputs(&fixture.witness);
        let input_points = Fixture::input_points(&batch);
        let (claims, points) = memory_read_verify::verify_inputs(
            &replay_batch,
            &wire,
            &mut transcript,
            &inputs,
            &input_points,
        )
        .unwrap();
        assert_eq!(prover_transcript.state(), transcript.state());

        if log_t == 4 {
            let mut statement = fixture.statement.clone();
            statement.device.outputs[0] ^= 1;
            let (changed, challenges, mut transcript) = fixture.batch(&statement);
            assert!(changed
                .verify(&inputs, &input_points, &challenges, &wire, &mut transcript)
                .is_err());
        }

        let registers = &batch.registers_read_checking;
        let ram = &batch.ram_read_checking;
        let output = batch.ram_output_check.as_ref().unwrap();
        let tables = Tables::replay(&fixture.witness, &fixture.bit, output.io());
        let sums = tables.sums(output.tau(), &fixture.r3, &challenges);
        let c = &challenges.registers_read_checking;
        let output_challenges = challenges.ram_output_check.as_ref().unwrap();
        assert_eq!(
            [
                registers
                    .input_claim(&inputs.registers_read_checking, c)
                    .unwrap(),
                ram.input_claim(&inputs.ram_read_checking, &challenges.ram_read_checking)
                    .unwrap(),
                output
                    .input_claim(inputs.ram_output_check.as_ref().unwrap(), output_challenges)
                    .unwrap(),
            ],
            sums
        );
        assert_eq!(sums[2], F128::zero());

        let z = &points.ram_read_checking.ram_ra;
        let (address, cycle) = z.split_at(6);
        let register_point = &z[1..];
        let values = &wire.values;
        let [rs1, rs2, rd] = tables
            .selectors
            .each_ref()
            .map(|table| evaluate(table, register_point));
        let registers_val = evaluate(&tables.registers, register_point);
        let ram_ra = evaluate(&tables.ram_ra, z);
        let ram_val = evaluate(&tables.ram, z);
        let ram_final = evaluate(&tables.final_ram, address);
        assert_eq!([values.rs1_ra, values.rs2_ra, values.rd_wa], [rs1, rs2, rd]);
        assert_eq!(values.registers_val, registers_val);
        assert_eq!([values.ram_ra, values.ram_val], [ram_ra, ram_val]);
        assert_eq!(values.ram_final, Some(ram_final));
        assert_eq!(claims.clone().into_wire(), wire.values);

        let register_points = &points.registers_read_checking;
        let output_points = points.ram_output_check.as_ref().unwrap();
        for point in [
            &register_points.rs1_ra,
            &register_points.rs2_ra,
            &register_points.rd_wa,
        ] {
            assert_eq!(point, register_point);
        }
        assert_eq!(
            register_points.registers_val,
            [&address[1..], &fixture.bit, cycle].concat()
        );
        assert_eq!(
            points.ram_read_checking.ram_val,
            [address, &fixture.bit, cycle].concat()
        );
        assert_eq!(
            output_points.ram_final,
            [address, &fixture.bit[..]].concat()
        );
        assert_eq!(
            registers
                .expected_output(
                    &registers.input_points(),
                    &claims.registers_read_checking,
                    register_points,
                    c
                )
                .unwrap(),
            evaluate(&cycle_weights(&fixture.r3, 32), register_point)
                * (c.rs1 * rs1 + c.rs2 * rs2 + c.rd * rd)
                * registers_val
        );
        assert_eq!(
            ram.expected_output(
                &ram.input_points(),
                &claims.ram_read_checking,
                &points.ram_read_checking,
                &challenges.ram_read_checking
            )
            .unwrap(),
            evaluate(&cycle_weights(&fixture.r3, 64), z) * ram_ra * ram_val
        );
        let tau: Vec<_> = (0..64).map(|k| basis(output.tau(), k)).collect();
        assert_eq!(
            output
                .expected_output(
                    &Default::default(),
                    claims.ram_output_check.as_ref().unwrap(),
                    output_points,
                    output_challenges
                )
                .unwrap(),
            evaluate(&tau, address)
                * evaluate(&tables.mask, address)
                * (ram_final + evaluate(&tables.public, address))
        );
        let (head, _) = batch
            .begin_batch(
                &inputs,
                &challenges,
                &mut ClaimRecorder::derived_inputs(),
                &mut fixture.batch(&fixture.statement).2,
            )
            .unwrap();
        assert_eq!((head.max_num_vars, head.max_degree), (6 + log_t, 3));
        assert_eq!(batch.output_claim_count(), 7);
    }
}

// keep: (c) the public IO mask and value extensions equal their full tables at
// every interval end
#[test]
fn public_io_extensions_equal_full_cube_tables_including_domain_boundary() {
    let fixture = Fixture::new(4);
    let mut io = PublicIoMemory::new(&fixture.statement.device).unwrap();
    let mut rng = StdRng::seed_from_u64(0x0004_0128);
    for a in [5, 6, 7] {
        let address = point(&mut rng, a);
        for (start, end) in [(0, 1 << a), (1, 1 << a), (io.io_mask_start, io.io_mask_end)] {
            io.io_mask_start = start;
            io.io_mask_end = end;
            let mask = (0..1 << a)
                .map(|k| F128::from_u64(u64::from(start <= k && k < end)))
                .collect::<Vec<_>>();
            let mut values = vec![F128::zero(); 1 << a];
            for segment in &io.segments {
                for (offset, value) in segment.words.iter().enumerate() {
                    values[segment.start_index as usize + offset] = word(*value, &fixture.bit);
                }
            }
            assert_eq!(io_mask(&io, &address).unwrap(), evaluate(&mask, &address));
            assert_eq!(
                val_io(&io, &address, &fixture.bit).unwrap(),
                evaluate(&values, &address)
            );
        }
    }
}

struct DensePrepare(Arc<DenseTables>);
struct DenseTables {
    openings: BTreeMap<RelationId, BTreeMap<OpeningId, Polynomial<F128>>>,
    derived: BTreeMap<RelationId, BTreeMap<DerivedId, Polynomial<F128>>>,
}

macro_rules! dense_prepare {
    ($relation:ident) => {
        impl PrepareKernelWithPlane<F128, $relation<F128>, BinaryJoltPlane, BinaryProofState>
            for DensePrepare
        {
            fn prepare_with_plane(
                &self,
                _session: &mut BinaryProofState,
                _witness: BinaryWitnessView<'_>,
                inputs: ProverInputs<'_, F128, $relation<F128>>,
            ) -> Result<
                Box<dyn SumcheckKernel<F128, BinaryProofState, Relation = $relation<F128>>>,
                KernelError<F128>,
            > {
                Ok(Box::new(
                    NaiveSumcheckProver::new(
                        &inputs,
                        self.0.openings[&inputs.relation.id()].clone(),
                        self.0.derived[&inputs.relation.id()].clone(),
                        BindingOrder::LowToHigh,
                    )?
                    .with_proof_state(),
                ))
            }
        }
    };
}
dense_prepare!(RegistersReadChecking);
dense_prepare!(RamReadChecking);
dense_prepare!(RamOutputCheck);

// keep: (c) each padded member enters the batch with its window scale, with
// dense random tables so that no term vanishes
#[test]
fn memory_read_dense_cubic_members_have_the_specified_zero_extension_scales() {
    let fixture = Fixture::new(3);
    let (batch, challenges, mut transcript) = fixture.batch(&fixture.statement);
    let tau = batch.ram_output_check.as_ref().unwrap().tau();
    let mut rng = StdRng::seed_from_u64(0x0406_0303);
    let public = Tables::replay(
        &fixture.witness,
        &fixture.bit,
        batch.ram_output_check.as_ref().unwrap().io(),
    );
    let mut tables = Tables {
        selectors: std::array::from_fn(|_| point(&mut rng, 32 * 8)),
        registers: point(&mut rng, 32 * 8),
        ram_ra: point(&mut rng, 64 * 8),
        ram: point(&mut rng, 64 * 8),
        final_ram: point(&mut rng, 64),
        public: public.public,
        mask: public.mask,
    };
    let sums = tables.sums(tau, &fixture.r3, &challenges);
    let selected = tables
        .mask
        .iter()
        .position(|value| *value == F128::one())
        .unwrap();
    let weight = basis(tau, selected);
    assert!(!weight.is_zero());
    tables.final_ram[selected] += sums[2] * weight.inverse().unwrap();
    assert_eq!(tables.sums(tau, &fixture.r3, &challenges)[2], F128::zero());
    let rs1 = challenges.registers_read_checking.rs1;
    assert!(!rs1.is_zero());
    let inputs = MemoryReadBatchInputClaims {
        registers_read_checking: RegistersReadCheckingInputClaims {
            rs1_value: sums[0] * rs1.inverse().unwrap(),
            rs2_value: F128::zero(),
            rd_pre_value: F128::zero(),
            ..Default::default()
        },
        ram_read_checking: RamReadCheckingInputClaims {
            ram_read_value: sums[1],
        },
        ram_output_check: Some(Default::default()),
    };
    let inputs_points = Fixture::input_points(&batch);
    let reg_weights = cycle_weights(&fixture.r3, 32);
    let ram_weights = cycle_weights(&fixture.r3, 64);
    let output_weights: Vec<_> = (0..64).map(|k| basis(tau, k)).collect();
    let openings = [
        (
            RelationId::RegistersReadChecking,
            vec![
                (VirtualPolynomial::Rs1Ra, &tables.selectors[0]),
                (VirtualPolynomial::Rs2Ra, &tables.selectors[1]),
                (VirtualPolynomial::RdWa, &tables.selectors[2]),
                (VirtualPolynomial::RegistersVal, &tables.registers),
            ],
        ),
        (
            RelationId::RamReadChecking,
            vec![
                (VirtualPolynomial::RamRa, &tables.ram_ra),
                (VirtualPolynomial::RamVal, &tables.ram),
            ],
        ),
        (
            RelationId::RamOutputCheck,
            vec![(VirtualPolynomial::RamFinal, &tables.final_ram)],
        ),
    ]
    .into_iter()
    .map(|(relation, members)| {
        let members = members.into_iter().map(|(id, table)| {
            (
                OpeningId::virtual_polynomial(id, relation),
                Polynomial::new(table.clone()),
            )
        });
        (relation, members.collect())
    })
    .collect();
    let derived = [
        (
            RelationId::RegistersReadChecking,
            vec![(
                DerivedId::RegistersReadChecking(ReadCheckingDerived::EqCycle),
                &reg_weights,
            )],
        ),
        (
            RelationId::RamReadChecking,
            vec![(
                DerivedId::RamReadChecking(ReadCheckingDerived::EqCycle),
                &ram_weights,
            )],
        ),
        (
            RelationId::RamOutputCheck,
            [
                (OutputCheckDerived::EqTau, &output_weights),
                (OutputCheckDerived::IoMask, &tables.mask),
                (OutputCheckDerived::ValIo, &tables.public),
            ]
            .map(|(id, table)| (DerivedId::RamOutputCheck(id), table))
            .to_vec(),
        ),
    ]
    .into_iter()
    .map(|(relation, members)| {
        let members = members.into_iter();
        let members = members.map(|(id, table)| (id, Polynomial::new(table.clone())));
        (relation, members.collect())
    })
    .collect();
    let prepare = Arc::new(DenseTables { openings, derived });
    let kernels = MemoryReadBatchKernels {
        registers_read_checking: Box::new(DensePrepare(Arc::clone(&prepare))),
        ram_read_checking: Box::new(DensePrepare(Arc::clone(&prepare))),
        ram_output_check: Box::new(DensePrepare(prepare)),
    };
    let proof = batch
        .prove(
            &mut KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
                &kernels,
                Box::new(narrow(&fixture.witness).plane_view()),
                BinaryProofState::for_witness(narrow(&fixture.witness)).unwrap(),
            ),
            &mut SequentialRounds,
            &inputs,
            &inputs_points,
            &challenges,
            ClaimRecorder::derived_inputs(),
            &mut transcript,
        )
        .unwrap();
    let z = &proof.output_points.ram_read_checking.ram_ra;
    let c = &challenges.registers_read_checking;
    let reg_point = &z[1..];
    let reg = evaluate(&reg_weights, reg_point)
        * (c.rs1 * evaluate(&tables.selectors[0], reg_point)
            + c.rs2 * evaluate(&tables.selectors[1], reg_point)
            + c.rd * evaluate(&tables.selectors[2], reg_point))
        * evaluate(&tables.registers, reg_point);
    let ram = evaluate(&ram_weights, z) * evaluate(&tables.ram_ra, z) * evaluate(&tables.ram, z);
    let output = evaluate(&output_weights, &z[..6])
        * evaluate(&tables.mask, &z[..6])
        * (evaluate(&tables.final_ram, &z[..6]) + evaluate(&tables.public, &z[..6]));
    for value in [reg, ram, output] {
        assert!(!value.is_zero());
    }
    let (verifier_batch, verifier_challenges, mut twin) = fixture.batch(&fixture.statement);
    let (head, coefficients) = batch
        .begin_batch(
            &inputs,
            &challenges,
            &mut ClaimRecorder::derived_inputs(),
            &mut fixture.batch(&fixture.statement).2,
        )
        .unwrap();
    assert_eq!(head.max_num_vars, 9);
    assert_eq!(head.max_degree, 3);
    assert_eq!(
        head.members
            .iter()
            .map(|member| member.windows.as_slice())
            .collect::<Vec<_>>(),
        [&[(1, 8)][..], &[(0, 9)][..], &[(0, 6)][..]]
    );
    let tail_scale: F128 = z[6..].iter().map(|r| F128::one() + *r).product();
    let head_scale = F128::one() + z[0];
    assert!(!head_scale.is_zero());
    assert!(!tail_scale.is_zero());
    assert_ne!(head_scale, F128::one());
    assert_ne!(tail_scale, F128::one());
    for coefficient in [
        coefficients.registers_read_checking,
        coefficients.ram_read_checking,
        coefficients.ram_output_check.unwrap(),
    ] {
        assert!(!coefficient.is_zero());
    }
    assert_ne!(
        proof.final_claim,
        coefficients.registers_read_checking * reg
            + coefficients.ram_read_checking * ram
            + coefficients.ram_output_check.unwrap() * output
    );
    assert_eq!(
        proof.final_claim,
        coefficients.registers_read_checking * head_scale * reg
            + coefficients.ram_read_checking * ram
            + coefficients.ram_output_check.unwrap() * tail_scale * output
    );
    let wire = BatchProof {
        rounds: proof.recorded.proof,
        values: proof.output_claims.into_wire(),
    };
    let verified_points = verifier_batch
        .verify(
            &inputs,
            &inputs_points,
            &verifier_challenges,
            &wire,
            &mut twin,
        )
        .unwrap();
    assert_eq!(verified_points.ram_read_checking.ram_ra, *z);
    assert_eq!(transcript.state(), twin.state());
}
