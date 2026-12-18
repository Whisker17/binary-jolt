//! Batch `memory.value` evaluates replayed pre-state and final-state tables at seeded points.

use super::read::evaluate;
use super::read_checking_support::{basis, point, word};
use crate::{execute::run_in_pool, support};
use binary_jolt_arith::{Bytecode, Layout};
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::plane::{BinaryJoltPlane, BinaryJoltWitness};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::memory::value::{
    evaluate_words, MemoryValueBatchKernels, MemoryValueBatchSumchecks,
};
use binary_jolt_prover::stages::{Proved, StageProver};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::claims::val_evaluation::{
    RamValEvaluationInputClaims, RegistersValEvaluationInputClaims,
};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::program::MachineConfig;
use binary_jolt_verifier::proof::{BatchProof, ReadCheckingValues};
use binary_jolt_verifier::public::ram_init;
use binary_jolt_verifier::stages::memory::read::{
    MemoryReadBatchOutputClaims, MemoryReadBatchOutputPoints, MemoryReadBatchSumchecks,
    Output as MemoryReadBatchOutput,
};
use binary_jolt_verifier::stages::memory::value::{
    verify::{self, Output},
    MemoryValueBatchInputClaims, MemoryValueBatchInputPoints,
};
use binary_jolt_verifier::stages::router::slots::{
    Output as RouterSlotsBatchOutput, RouterShortOutputClaims, RouterSlotsBatchOutputClaims,
};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::sumcheck::RoundEvidence;
use binary_jolt_verifier::transcript::recorded_fixture;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_field::{One, Ring, Zero, F128};
use jolt_kernels::KernelContext;
use jolt_sumcheck::{CompressedSumcheckProof, SequentialRounds};
use jolt_transcript::FieldTranscript;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rand::{rngs::StdRng, SeedableRng};
use std::sync::Arc;
use support::replay::{self, State};
use support::{narrow, RecordedTranscript};

type StageProof = Proved<F128, MemoryValueBatchSumchecks<F128>, CompressedSumcheckProof<F128>>;

/// The fixture's memory layout with the given input region and stack.
fn memory_layout(m: &MemoryLayout, max_input_size: u64, stack_size: u64) -> MemoryLayout {
    MemoryLayout::try_new(&MemoryConfig {
        max_input_size,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size,
        heap_size: 0,
        program_size: Some(m.program_size),
    })
    .unwrap()
}

/// A statement whose input region holds `inputs`, over a program of `jal 0`
/// rows in a RAM domain of `log_k` words.
fn input_fixture(
    inputs: &[u64],
    log_k: u8,
) -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
) {
    let (mut statement, source, witness) = support::counting_loop();
    let words = inputs.len() as u64;
    statement.device.memory_layout =
        memory_layout(&statement.device.memory_layout, 8 * words, 16 << 20);
    statement.device.inputs = inputs.iter().flat_map(|word| word.to_le_bytes()).collect();
    let original: &Bytecode = source.bytecode();
    let layout = Layout::new(
        original.log_K(),
        usize::from(log_k),
        statement.device.memory_layout.get_lowest_address(),
    )
    .unwrap();
    let program: Vec<_> = (0..1_u64 << original.log_K())
        .map(|index| (original.pc_base() + 4 * index, 0x0000_006f))
        .collect();
    let preprocessing = ProverPreprocessing::new(
        support::harness::bytecode(&program, &layout),
        vec![],
        MachineConfig::default(),
        (),
        original.pc_base(),
    )
    .unwrap();
    (statement, preprocessing, witness)
}

fn checked<'a>(
    preprocessing: &'a ProverPreprocessing<TransparentBits>,
    statement: &'a Statement,
    witness: &BinaryJoltWitness,
    log_k: u8,
) -> CheckedInputs<'a, TransparentBits> {
    let log_T = witness.trace_exponent().unwrap();
    CheckedInputs::of_statement(preprocessing, statement, log_T, log_k, witness.final_pc()).unwrap()
}

fn transcript() -> RecordedTranscript {
    recorded_fixture(b"rv64i-stage5-batch")
}

fn read_output(
    checked: &CheckedInputs<'_, TransparentBits>,
    a_ram: &[F128],
    r_bit: &[F128],
    r_4: &[F128],
    values: &ReadCheckingValues,
) -> MemoryReadBatchOutput {
    let relations = MemoryReadBatchSumchecks::new(
        checked.layout(),
        r_bit.to_vec(),
        r_4.to_vec(),
        Arc::clone(checked.shared_io()),
        transcript()
            .challenge_vector(checked.layout().log_K_ram())
            .unwrap(),
    )
    .unwrap();
    let register_point: Vec<_> = a_ram[1..].iter().chain(r_4).copied().collect();
    let ram_point: Vec<_> = a_ram.iter().chain(r_4).copied().collect();
    MemoryReadBatchOutput {
        log_K_ram: a_ram.len(),
        claims: MemoryReadBatchOutputClaims::from_wire(values),
        points: MemoryReadBatchOutputPoints {
            registers_read_checking: relations
                .registers_read_checking
                .derive_opening_points(&register_point, &Default::default())
                .unwrap(),
            ram_read_checking: relations
                .ram_read_checking
                .derive_opening_points(&ram_point, &Default::default())
                .unwrap(),
            ram_output_check: Some(
                relations
                    .ram_output_check
                    .as_ref()
                    .unwrap()
                    .derive_opening_points(a_ram, &Default::default())
                    .unwrap(),
            ),
        },
        #[cfg(not(target_os = "zkvm"))]
        ports: Default::default(),
        protection_weight: F128::zero(),
    }
}

fn router_slots(x: Vec<F128>) -> RouterSlotsBatchOutput {
    let zero = F128::zero();
    RouterSlotsBatchOutput {
        x,
        claims: RouterSlotsBatchOutputClaims {
            router_short: RouterShortOutputClaims {
                variant: zero,
                shift: zero,
                memory: zero,
                compare: zero,
                branch: zero,
            },
        },
        #[cfg(not(target_os = "zkvm"))]
        memory: None,
    }
}

fn read_values(registers_val: F128, ram_val: F128, ram_final: F128) -> ReadCheckingValues {
    ReadCheckingValues {
        rs1_ra: F128::zero(),
        rs2_ra: F128::zero(),
        rd_wa: F128::zero(),
        ram_ra: F128::zero(),
        registers_val,
        ram_val,
        ram_final: Some(ram_final),
        pair: None,
        ports: Default::default(),
    }
}

fn join(parts: [&[F128]; 2]) -> Vec<F128> {
    parts.concat()
}

/// The multilinear extension of sparse `words` at `(address, bit)`.
fn sparse(words: &[(u64, u64)], address: &[F128], bit: &[F128]) -> F128 {
    words
        .iter()
        .map(|&(index, value)| basis(address, index as usize) * word(value, bit))
        .sum()
}

struct Fixture {
    statement: Statement,
    preprocessing: ProverPreprocessing<TransparentBits>,
    witness: BinaryJoltWitness,
    a_ram: Vec<F128>,
    r_bit: Vec<F128>,
    r_4: Vec<F128>,
    memory_read: ReadCheckingValues,
    rd: Vec<F128>,
    ra: Vec<F128>,
    store: Vec<F128>,
    inc: Vec<F128>,
}
impl Fixture {
    fn new() -> Self {
        let (mut statement, preprocessing, source) = support::counting_loop();
        statement.device.memory_layout = memory_layout(&statement.device.memory_layout, 8, 512);
        let layout = Layout::new(
            source.layout().log_K_bytecode(),
            6,
            source.layout().lowest_address(),
        )
        .unwrap();
        let witness = BinaryJoltWitness::synthetic(
            0x5_0128,
            layout,
            StaticBytecode::new(Arc::clone(source.bytecode())).unwrap(),
            &statement.device.memory_layout,
            source.initial_ram().to_vec(),
            5,
        )
        .unwrap();
        let entry_pc = witness.bytecode().rows()
            [witness.layout().bytecode_index(&witness.bits()[0]) as usize]
            .pc;
        let mut rng = StdRng::seed_from_u64(0xa501_5813);
        let a_ram = point(&mut rng, 6);
        let r_bit = point(&mut rng, 6);
        let r_4 = point(&mut rng, 5);
        let a_reg = &a_ram[a_ram.len() - 5..];
        let mut state = State::new(entry_pc);
        for &(index, value) in witness.initial_ram() {
            state.set_ram_word(index, value);
        }
        let mut registers = Vec::new();
        let mut ram = Vec::new();
        let mut rd = Vec::new();
        let mut ra = Vec::new();
        let mut store = Vec::new();
        let mut inc = Vec::new();
        for (j, bits) in witness.bits().iter().enumerate() {
            registers.extend(state.registers.iter().map(|value| word(*value, &r_bit)));
            ram.extend((0..64).map(|k| word(state.ram.get(&k).copied().unwrap_or(0), &r_bit)));
            let row = &witness.bytecode().rows()[witness.layout().bytecode_index(bits) as usize];
            let is_store = row.variant.unwrap().is_store();
            let ram_index = witness.layout().ram_index(bits);
            rd.push(basis(a_reg, usize::from(row.rd)));
            ra.push(basis(&a_ram, ram_index as usize));
            store.push(F128::from_u64(u64::from(is_store)));
            inc.push(word(witness.layout().inc(bits), &r_bit));
            let base = replay::base_words(
                witness.layout(),
                row,
                bits,
                &state.registers,
                &state.ram,
                witness.cycle_words(j).unwrap().next_pc,
            );
            if is_store {
                state.set_ram_word(ram_index, base.ram_read_value ^ witness.layout().inc(bits));
            } else {
                state.registers[usize::from(row.rd)] = base.rd_write_value;
            }
        }
        let final_ram: Vec<_> = (0..64)
            .map(|k| word(state.ram.get(&k).copied().unwrap_or(0), &r_bit))
            .collect();
        let memory_read = read_values(
            evaluate(&registers, &join([a_reg, &r_4])),
            evaluate(&ram, &join([&a_ram, &r_4])),
            evaluate(&final_ram, &a_ram),
        );
        let preprocessing = ProverPreprocessing::new(
            Arc::clone(witness.bytecode()),
            preprocessing.image(),
            MachineConfig::default(),
            (),
            entry_pc,
        )
        .unwrap();
        Self {
            statement,
            preprocessing,
            witness,
            a_ram,
            r_bit,
            r_4,
            memory_read,
            rd,
            ra,
            store,
            inc,
        }
    }
    fn checked(&self) -> CheckedInputs<'_, TransparentBits> {
        checked(&self.preprocessing, &self.statement, &self.witness, 6)
    }
    fn source(&self) -> MemoryValueBatchInputPoints<F128> {
        let a_reg = &self.a_ram[self.a_ram.len() - 5..];
        let ram_final = join([&self.a_ram, &self.r_bit]);
        MemoryValueBatchInputPoints {
            registers_val_evaluation: RegistersValEvaluationInputClaims {
                registers_val: [a_reg, &self.r_bit, &self.r_4].concat(),
            },
            ram_val_evaluation: RamValEvaluationInputClaims {
                ram_val: join([&ram_final, &self.r_4]),
                ram_initial_image: ram_final.clone(),
                ram_final,
            },
        }
    }
    fn memory_read(&self, checked: &CheckedInputs<'_, TransparentBits>) -> MemoryReadBatchOutput {
        read_output(
            checked,
            &self.a_ram,
            &self.r_bit,
            &self.r_4,
            &self.memory_read,
        )
    }
    /// The batch's input claims as the verifier derives them from upstream.
    fn inputs(&self) -> MemoryValueBatchInputClaims<F128> {
        let checked = self.checked();
        verify::from_upstream(
            &checked,
            &router_slots(self.r_bit.clone()),
            &self.memory_read(&checked),
            None,
            &Default::default(),
            Default::default(),
            ram_init::evaluate_words,
        )
        .unwrap()
        .claims
    }
    fn batch(&self) -> MemoryValueBatchSumchecks<F128> {
        MemoryValueBatchSumchecks::new(&self.checked(), &self.source()).unwrap()
    }
    fn prove(&self) -> (StageProof, RecordedTranscript) {
        let batch = self.batch();
        let mut transcript = transcript();
        let challenges = batch.draw_ordered_challenges(&mut transcript).unwrap();
        let proof = batch
            .prove(
                &mut KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
                    &MemoryValueBatchKernels::default(),
                    Box::new(narrow(&self.witness).plane_view()),
                    BinaryProofState::for_witness(narrow(&self.witness)).unwrap(),
                ),
                &mut SequentialRounds,
                &self.inputs(),
                &batch.input_points(),
                &challenges,
                ClaimRecorder::derived_inputs(),
                &mut transcript,
            )
            .unwrap();
        (proof, transcript)
    }
    fn verify(
        &self,
        proof: &StageProof,
        transcript: &mut RecordedTranscript,
    ) -> Result<Output, BinaryJoltVerifierError> {
        let checked = self.checked();
        let wire = BatchProof {
            rounds: proof.recorded.proof.clone(),
            values: proof.output_claims.clone().into_wire(),
        };
        verify::verify_with_advice(
            &checked,
            &wire.values,
            RoundEvidence::Owned(&wire.rounds),
            transcript,
            &router_slots(self.r_bit.clone()),
            &self.memory_read(&checked),
            None,
            &Default::default(),
            Default::default(),
            |_, _| None,
        )
    }
}

// keep: (c) claims equal the replayed cube sums, and the four wire values and
// both output expressions equal table evaluations at the verified endpoint
#[test]
fn value_batch_proves_the_replayed_state_and_cube_definitions() {
    let fixture = Fixture::new();
    let batch = fixture.batch();
    let inputs = fixture.inputs();
    assert_eq!(
        inputs.ram_val_evaluation.ram_initial_image,
        sparse(
            &fixture.preprocessing.image(),
            &fixture.a_ram,
            &fixture.r_bit
        )
    );
    let challenges = batch.draw_ordered_challenges(&mut transcript()).unwrap();
    let (registers, ram) = (&batch.registers_val_evaluation, &batch.ram_val_evaluation);
    let c = &challenges.ram_val_evaluation;
    let one = F128::one();
    let lt: Vec<F128> = (0..32)
        .map(|j| (j + 1..32).map(|k| basis(&fixture.r_4, k)).sum())
        .collect();
    let register_sum: F128 = (0..32)
        .map(|j| lt[j] * fixture.rd[j] * (one + fixture.store[j]) * fixture.inc[j])
        .sum();
    let ram_sum: F128 = (0..32)
        .map(|j| {
            (c.val_coefficient * lt[j] + c.final_coefficient)
                * fixture.ra[j]
                * fixture.store[j]
                * fixture.inc[j]
        })
        .sum();
    assert_eq!(
        registers
            .input_claim(
                &inputs.registers_val_evaluation,
                &challenges.registers_val_evaluation
            )
            .unwrap(),
        register_sum
    );
    assert_eq!(
        ram.input_claim(&inputs.ram_val_evaluation, c).unwrap(),
        ram_sum
    );
    assert_eq!((registers.rounds(), ram.degree()), (5, 4));

    let (proof, prover_transcript) = fixture.prove();
    assert_eq!(batch.opening_values(&proof.output_claims).len(), 4);
    let mut verifier_transcript = transcript();
    let output = fixture.verify(&proof, &mut verifier_transcript).unwrap();
    assert_eq!(output.points, proof.output_points);
    assert_eq!(output.claims, proof.output_claims);
    assert_eq!(prover_transcript.state(), verifier_transcript.state());

    let r_5 = output.r_5();
    let [rd, ra, store, inc, less] = [&fixture.rd, &fixture.ra, &fixture.store, &fixture.inc, &lt]
        .map(|table| evaluate(table, r_5));
    let wire = proof.output_claims.clone().into_wire();
    assert_eq!(
        [wire.rd_wa, wire.ram_ra, wire.store, wire.inc],
        [rd, ra, store, inc]
    );
    let input_points: MemoryValueBatchInputPoints<F128> = batch.input_points();
    assert_eq!(
        registers
            .expected_output(
                &input_points.registers_val_evaluation,
                &output.claims.registers_val_evaluation,
                &output.points.registers_val_evaluation,
                &challenges.registers_val_evaluation
            )
            .unwrap(),
        less * rd * (one + store) * inc
    );
    assert_eq!(
        ram.expected_output(
            &input_points.ram_val_evaluation,
            &output.claims.ram_val_evaluation,
            &output.points.ram_val_evaluation,
            c
        )
        .unwrap(),
        (c.val_coefficient * less + c.final_coefficient) * ra * store * inc
    );
    let register_points = &output.points.registers_val_evaluation;
    let ram_points = &output.points.ram_val_evaluation;
    assert_eq!(register_points.store, r_5);
    assert_eq!(register_points.store, ram_points.store);
    assert_eq!(register_points.inc, ram_points.inc);
    assert_eq!(register_points.rd_wa, join([&fixture.a_ram[1..], r_5]));
    assert_eq!(register_points.inc, join([&fixture.r_bit, r_5]));
    assert_eq!(ram_points.ram_ra, join([&fixture.a_ram, r_5]));
}

// keep: (e) the batch rejects shifted upstream points, split output aliases and
// a changed input word
#[test]
fn value_batch_rejects_inconsistent_points_aliases_and_initial_ram() {
    let mut fixture = Fixture::new();
    let (proof, _) = fixture.prove();
    for cell in 0..3 {
        let mut source = fixture.source();
        let point = match cell {
            0 => &mut source.registers_val_evaluation.registers_val,
            1 => &mut source.ram_val_evaluation.ram_val,
            _ => &mut source.ram_val_evaluation.ram_final,
        };
        point[0] += F128::one();
        assert!(MemoryValueBatchSumchecks::new(&fixture.checked(), &source).is_err());
    }
    let batch = fixture.batch();
    for alias in 0..2 {
        let mut claims = proof.output_claims.clone();
        let value = match alias {
            0 => &mut claims.ram_val_evaluation.store,
            _ => &mut claims.ram_val_evaluation.inc,
        };
        *value += F128::one();
        let mut transcript = transcript();
        let challenges = batch.draw_ordered_challenges(&mut transcript).unwrap();
        assert!(batch
            .verify_hosted(
                &fixture.inputs(),
                &fixture.source(),
                &challenges,
                &claims,
                &proof.recorded.proof,
                &[],
                &mut transcript,
                &[],
            )
            .is_err());
    }
    let initial = |fixture: &Fixture| {
        ram_init::evaluate(&fixture.checked(), &fixture.a_ram, &fixture.r_bit).unwrap()
    };
    let original = initial(&fixture);
    assert_eq!(
        original,
        sparse(
            fixture.checked().input_words(),
            &fixture.a_ram,
            &fixture.r_bit
        )
    );
    fixture.statement.device.inputs[0] ^= 1;
    let delta = basis(&fixture.a_ram, 0) * basis(&fixture.r_bit, 0);
    assert_ne!(delta, F128::zero());
    assert_eq!(original + initial(&fixture), delta);
    assert!(fixture.verify(&proof, &mut transcript()).is_err());
}

// keep: (c) a public image with gaps enters the RAM claim as its extension at
// the final-RAM point
#[test]
fn public_image_term_is_the_gapped_image_extension_at_the_final_point() {
    let (mut statement, source, witness) = support::counting_loop();
    statement.device.memory_layout = memory_layout(&statement.device.memory_layout, 8, 512);
    let image = vec![
        (5, 0x0123_4567_89ab_cdef),
        (6, 0x8000_0000_0000_0001),
        (11, u64::MAX),
        (19, 0xf0e1_d2c3_b4a5_9687),
    ];
    let preprocessing = ProverPreprocessing::<TransparentBits>::new(
        Arc::clone(source.shared_bytecode().bytecode()),
        image.clone(),
        MachineConfig::default(),
        (),
        source.program().metadata().entry_pc,
    )
    .unwrap();
    assert!(preprocessing.program().public().is_some());
    let checked = checked(&preprocessing, &statement, &witness, 6);
    let mut rng = StdRng::seed_from_u64(0x5_1a6e);
    let x = point(&mut rng, 17);
    let r_4 = point(&mut rng, checked.log_T());
    let a_ram = point(&mut rng, 6);
    let zero = F128::zero();
    let memory_read = read_output(
        &checked,
        &a_ram,
        &x[..6],
        &r_4,
        &read_values(zero, zero, zero),
    );
    let output_check = memory_read.points.ram_output_check.as_ref().unwrap();
    assert_eq!(output_check.ram_final, join([&a_ram, &x[..6]]));
    let expected = sparse(&image, &a_ram, &x[..6]);
    let inputs = verify::from_upstream(
        &checked,
        &router_slots(x),
        &memory_read,
        None,
        &Default::default(),
        Default::default(),
        ram_init::evaluate_words,
    )
    .unwrap();
    assert_eq!(inputs.claims.ram_val_evaluation.ram_initial_image, expected);
}

// keep: (c) split tables cover sparse input addresses at every RAM width, and
// outputs and the panic bit stay out of the initial RAM
#[test]
fn ram_initial_input_split_tables_cover_sparse_input_addresses() {
    let mut rng = StdRng::seed_from_u64(0x5000_ffff);
    for log_k in [5, 6, 20_u8] {
        let words = (1_u64 << log_k) / 4;
        let table = [
            (0, 0x0123_4567_89ab_cdef_u64),
            (words / 2, u64::MAX),
            (words - 1, 0xf000_0000_0000_0001),
        ];
        let mut inputs = vec![0; words as usize];
        for (index, value) in table {
            inputs[index as usize] = value;
        }
        let (mut statement, preprocessing, witness) = input_fixture(&inputs, log_k);
        let address = point(&mut rng, usize::from(log_k));
        let bit = point(&mut rng, 6);
        let expected = sparse(&table, &address, &bit);
        let original = checked(&preprocessing, &statement, &witness, log_k);
        assert_eq!(
            ram_init::evaluate(&original, &address, &bit).unwrap(),
            expected
        );
        assert!(ram_init::evaluate(&original, &address[..address.len() - 1], &bit).is_err());
        assert!(ram_init::evaluate(&original, &address, &bit[..5]).is_err());
        let original_words = original.input_words().to_vec();
        statement.device.outputs = vec![0xff];
        statement.device.panic = true;
        let changed = checked(&preprocessing, &statement, &witness, log_k);
        assert_eq!(changed.input_words(), original_words);
        assert_eq!(
            ram_init::evaluate(&changed, &address, &bit).unwrap(),
            expected
        );
    }
}

// keep: (c) the parallel fold reads the right literal word on both sides of a
// chunk boundary
#[test]
fn ram_initial_input_parallel_fold_selects_literal_words_across_chunk_boundaries() {
    let mut inputs = vec![2; 8193];
    for index in [4096, 8192] {
        inputs[index] = 0x8877_6655_4433_2211;
    }
    let (statement, preprocessing, witness) = input_fixture(&inputs, 20);
    let checked = checked(&preprocessing, &statement, &witness, 20);
    for threads in [1, 12] {
        for (index, expected) in [(4095, 0), (4096, 1), (8191, 0), (8192, 1), (16384, 0)] {
            let address: Vec<_> = (0..20)
                .map(|coordinate| F128::from_u64((index >> coordinate) & 1))
                .collect();
            let found = run_in_pool(threads, || {
                evaluate_words(
                    &checked,
                    checked.input_words(),
                    &address,
                    &[F128::zero(); 6],
                )
            });
            assert_eq!(
                found.unwrap(),
                F128::from_u64(expected),
                "address {index}, threads {threads}"
            );
        }
    }
}
