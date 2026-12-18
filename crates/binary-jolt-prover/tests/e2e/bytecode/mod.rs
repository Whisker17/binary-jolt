//! Batch-local bytecode checking, address products and the authenticated terminal columns.

#[path = "../../support/bytecode.rs"]
mod bytecode_support;
use crate::{execute::run_in_pool, support};
use binary_jolt_arith::{BitsRow, Bytecode, Chunk, Codec, Configuration, Layout, Stride};
use binary_jolt_kernels::memory::{row_weights, RowWeight};
use binary_jolt_prover::commitment::{
    transparent::{TransparentBits, TransparentCommitment, TransparentOpening},
    BitsCommitmentProver,
};
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::plane::BinaryJoltPlane;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::public_tables::bytecode_tables;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::memory::bytecode::{
    MemoryBytecodeBatchKernels, MemoryBytecodeBatchSumchecks,
};
use binary_jolt_prover::stages::reduce::cycles::{
    ReduceCyclesBatchKernels, ReduceCyclesBatchSumchecks,
};
use binary_jolt_prover::stages::{Proved, StageProver};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::claims::bits_reduction::BitsReductionInputClaims;
use binary_jolt_verifier::claims::bytecode_read::{
    BytecodeReadAddressChallenges, BytecodeReadAddressInputClaims, BytecodeReadCycleInputClaims,
};
use binary_jolt_verifier::claims::ram::ra_product::RamRaProductInputClaims;
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry, BitsOpening, Face};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::points::{eq_index, next, to_high_to_low, PointsError};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::{BatchProof, BitsColumns, BytecodeAddressValues, StaticColumns};
use binary_jolt_verifier::public::bytecode::{
    packed_columns, BytecodeReadPoints, BytecodeWeights, HaltSuccessor,
};
use binary_jolt_verifier::stages::memory::bytecode::bytecode_read::BytecodeReadAddress;
use binary_jolt_verifier::stages::memory::bytecode::verify as verify6a;
use binary_jolt_verifier::stages::memory::bytecode::{
    MemoryBytecodeBatchChallenges, MemoryBytecodeBatchInputClaims, MemoryBytecodeBatchInputPoints,
    MemoryBytecodeBatchSumchecks as VerifierMemoryBytecodeBatch,
};
use binary_jolt_verifier::stages::reduce::cycles::bits_reduction::BitsReduction;
use binary_jolt_verifier::stages::reduce::cycles::bytecode_read_cycle::BytecodeReadCycle;
use binary_jolt_verifier::stages::reduce::cycles::chunk_mirror::{
    ChunkMirror, ChunkMirrorInputClaims,
};
use binary_jolt_verifier::stages::reduce::cycles::ram_ra_product::RamRaProduct;
use binary_jolt_verifier::stages::reduce::cycles::verify as verify6b;
use binary_jolt_verifier::stages::reduce::cycles::{
    ReduceCyclesBatchChallenges, ReduceCyclesBatchInputClaims, ReduceCyclesBatchInputPoints,
    ReduceCyclesBatchOutputClaims, ReduceCyclesBatchOutputPoints,
};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::sumcheck::RoundEvidence;
use bytecode_support::{columns, functions, lift};
use common::constants::RAM_START_ADDRESS;
use jolt_field::{CanonicalEncoding, One, Ring, Zero, F128};
use jolt_kernels::{KernelContext, KernelError};
use jolt_poly::Polynomial;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_sumcheck::SequentialRounds;
use jolt_transcript::FieldTranscript;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::Arc;
use support::narrow;
use support::RecordedTranscript;

type BinaryTranscript = RecordedTranscript;
type AddressProof = Proved<F128, MemoryBytecodeBatchSumchecks<F128>, CompressedSumcheckProof<F128>>;
type TerminalProof = Proved<F128, ReduceCyclesBatchSumchecks<F128>, CompressedSumcheckProof<F128>>;

use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::params::TraceOpening;

/// The fixture's 32-row committed trace.
const GEOMETRY: BitsGeometry = BitsGeometry { log_rows: 5 };

/// The verifier's retained state of the fixture's trace commitment.
fn retained(
    commitment: &TransparentCommitment,
    twin: &mut BinaryTranscript,
) -> (BitsGeometry, TransparentCommitment) {
    TransparentBits::verify_commit(
        &(),
        HashSuite::Sha3_256,
        GEOMETRY,
        TraceOpening::Public,
        commitment,
        twin,
    )
    .unwrap()
}

fn static_columns<T: FieldTranscript<F128>>(transcript: &mut T) {
    let _ = binary_jolt_verifier::transcript::static_columns(transcript, Face::Bytecode);
}

fn bit(row: &BitsRow, y: usize) -> F128 {
    F128::from_u64((row[y / 64] >> (y % 64)) & 1)
}
fn point(rng: &mut StdRng, n: usize) -> Vec<F128> {
    (0..n).map(|_| F128::from_raw(rng.gen())).collect()
}
fn evaluate(values: Vec<F128>, p: &[F128]) -> F128 {
    Polynomial::new(values).evaluate(&to_high_to_low(p))
}
fn column_weights(
    weights: &BytecodeWeights<F128>,
    bytecode: &Bytecode,
    a_bc: &[F128],
) -> [F128; 5] {
    let codec = Codec::new(bytecode.lowest_address(), bytecode.pc_base());
    let columns = columns(bytecode, &codec, a_bc).unwrap();
    weights.from_columns(&columns, &codec, a_bc).unwrap()
}
fn cube(j: usize, n: usize) -> Vec<F128> {
    (0..n)
        .map(|i| F128::from_u64(((j >> i) & 1) as u64))
        .collect()
}

/// The address batch's relation on `bytecode` at `points`.
fn relation(
    bytecode: &Bytecode,
    points: BytecodeReadPoints<F128>,
    [entry, halt]: [u64; 2],
) -> BytecodeReadAddress<F128> {
    BytecodeReadAddress::new(
        bytecode.pc_base(),
        bytecode.log_K(),
        points,
        entry,
        halt,
        bytecode.configuration(),
        bytecode.extent(),
    )
    .unwrap()
}

struct ProvedFixture {
    address: AddressProof,
    batch: ReduceCyclesBatchSumchecks<F128>,
    inputs: ReduceCyclesBatchInputClaims<F128>,
    input_points: ReduceCyclesBatchInputPoints<F128>,
    proof: TerminalProof,
    transcript: BinaryTranscript,
    opening_proof: TransparentOpening,
    rho: Vec<F128>,
}
impl ProvedFixture {
    /// Draws the terminal batch's challenges and verifies its rounds on
    /// `inputs` and `outputs`.
    fn verify_terminal(
        &self,
        inputs: &ReduceCyclesBatchInputClaims<F128>,
        outputs: &ReduceCyclesBatchOutputClaims<F128>,
        transcript: &mut BinaryTranscript,
    ) -> Result<
        (
            ReduceCyclesBatchChallenges<F128>,
            ReduceCyclesBatchOutputPoints<F128>,
        ),
        BinaryJoltVerifierError,
    > {
        let challenges = self.batch.draw_challenges(transcript).unwrap();
        let (points, _) = self.batch.verify_hosted(
            inputs,
            &self.input_points,
            &challenges,
            outputs,
            &self.proof.recorded.proof,
            &[],
            transcript,
            &[],
        )?;
        Ok((challenges, points))
    }
}

fn preprocessing(
    bytecode: &Arc<Bytecode>,
    image: Vec<(u64, u64)>,
    program: ProgramMode,
    entry_pc: u64,
) -> ProverPreprocessing<TransparentBits> {
    let config = MachineConfig {
        program,
        ..MachineConfig::default()
    };
    ProverPreprocessing::new(Arc::clone(bytecode), image, config, (), entry_pc).unwrap()
}

fn checked<'a>(
    preprocessing: &'a ProverPreprocessing<TransparentBits>,
    statement: &'a Statement,
    witness: &BinaryJoltWitness,
    final_pc: u64,
) -> CheckedInputs<'a, TransparentBits> {
    let log_T = witness.trace_exponent().unwrap();
    CheckedInputs::of_statement(preprocessing, statement, log_T, 5, final_pc).unwrap()
}

struct Fixture {
    preprocessing: ProverPreprocessing<TransparentBits>,
    statement: Statement,
    witness: BinaryJoltWitness,
    batch: MemoryBytecodeBatchSumchecks<F128>,
    inputs: MemoryBytecodeBatchInputClaims<F128>,
    input_points: MemoryBytecodeBatchInputPoints<F128>,
    points: BytecodeReadPoints<F128>,
    x: Vec<F128>,
    a_ram: Vec<F128>,
}
impl Fixture {
    fn new() -> Self {
        let (statement, source_preprocessing, source) = support::counting_loop();
        let layout = Layout::new(6, 5, source.layout().lowest_address()).unwrap();
        let words = [
            support::asm::auipc(2, 0),
            support::asm::addi(2, 2, -8),
            support::asm::addi(1, 0, 0),
            support::asm::addi(3, 0, 3),
            support::asm::addi(1, 1, 1),
            support::asm::blt(1, 3, -4),
            support::asm::jolt_success(),
        ];
        let program: Vec<_> = words
            .into_iter()
            .enumerate()
            .map(|(i, word)| (RAM_START_ADDRESS + 4 * i as u64, word))
            .collect();
        let halt_pc = program.last().unwrap().0;
        let bytecode = StaticBytecode::new(support::harness::bytecode(&program, &layout)).unwrap();
        let seeded = BinaryJoltWitness::synthetic(
            0x0641_0b17,
            layout.clone(),
            bytecode.clone(),
            &statement.device.memory_layout,
            source.initial_ram().to_vec(),
            GEOMETRY.log_rows,
        )
        .unwrap();
        // Preserve the seeded trace rows and replace their arbitrary final successor.
        let witness = BinaryJoltWitness::from_bits(
            layout,
            bytecode,
            Arc::clone(seeded.bits()),
            source.initial_ram().to_vec(),
            halt_pc,
        )
        .unwrap();
        let entry_index = witness.layout().bytecode_index(&witness.bits()[0]) as usize;
        let entry_pc = witness.bytecode().rows()[entry_index].pc;
        let mut rng = StdRng::seed_from_u64(0x0060_1bca);
        let x = point(&mut rng, 17);
        let points = BytecodeReadPoints {
            r_bit: x[..6].to_vec(),
            q_variant: x[10..16].to_vec(),
            q_shift: x[12..15].to_vec(),
            q_access: x[11..15].to_vec(),
            q_key: x[14..17].to_vec(),
            a_reg: point(&mut rng, 5),
            r_3: point(&mut rng, 5),
            r_4: point(&mut rng, 5),
            r_5: point(&mut rng, 5),
        };
        let preprocessing = preprocessing(
            witness.bytecode(),
            source_preprocessing.image(),
            ProgramMode::Committed,
            entry_pc,
        );
        let inputs = MemoryBytecodeBatchInputClaims {
            bytecode_read_address: Self::claims(&witness, &points),
        };
        let checked = checked(&preprocessing, &statement, &witness, halt_pc);
        let verify6a::Inputs {
            batch,
            claims: inputs,
            points: input_points,
        } = verify6a::from_points(&checked, points.clone(), inputs).unwrap();
        assert_eq!(
            batch.bytecode_read_address.halt(),
            Some(statement.device.panic)
        );
        Self {
            preprocessing,
            statement,
            witness,
            batch,
            inputs,
            input_points,
            points,
            x,
            a_ram: point(&mut rng, 5),
        }
    }
    fn claims(
        witness: &BinaryJoltWitness,
        p: &BytecodeReadPoints<F128>,
    ) -> BytecodeReadAddressInputClaims<F128> {
        let mut values = [F128::zero(); 15];
        for (j, row) in witness.bits().iter().enumerate() {
            let fetched = &witness.bytecode().rows()[witness.layout().bytecode_index(row) as usize];
            let f = functions(witness.layout().configuration(), fetched, fetched.pc, p);
            for i in 0..14 {
                values[i] += eq_index(
                    if i < 9 {
                        &p.r_3
                    } else if i < 12 {
                        &p.r_4
                    } else {
                        &p.r_5
                    },
                    j,
                )
                .unwrap()
                    * f[i];
            }
            values[14] += eq_index(&p.r_3, j).unwrap()
                * lift(witness.cycle_words(j).unwrap().next_pc, &p.r_bit);
        }
        let [imm, fall_through_pc, pc_plus_imm, pc, variant, shift_kind, access_kind, key_kind, branch, rs1_ra, rs2_ra, rd_wa_read, rd_wa_write, store, next_pc] =
            values;
        BytecodeReadAddressInputClaims {
            imm,
            fall_through_pc,
            pc_plus_imm,
            pc,
            next_pc,
            variant,
            shift_kind,
            access_kind,
            key_kind,
            branch,
            rs1_ra,
            rs2_ra,
            rd_wa_read,
            rd_wa_write,
            store,
            exit: None,
            advice: None,
            ..Default::default()
        }
    }
    /// The address batch that `preprocessing`, `statement` and `final_pc` define.
    fn altered_batch(
        &self,
        preprocessing: &ProverPreprocessing<TransparentBits>,
        statement: &Statement,
        final_pc: u64,
    ) -> MemoryBytecodeBatchSumchecks<F128> {
        let checked = checked(preprocessing, statement, &self.witness, final_pc);
        verify6a::from_points(&checked, self.points.clone(), self.inputs.clone())
            .unwrap()
            .batch
    }
    /// Draws `batch`'s challenges from the committed trace's transcript and
    /// verifies the proved rounds on `inputs`.
    fn verify_address(
        &self,
        batch: &MemoryBytecodeBatchSumchecks<F128>,
        inputs: &MemoryBytecodeBatchInputClaims<F128>,
        address: &AddressProof,
    ) -> Result<(BinaryTranscript, MemoryBytecodeBatchChallenges<F128>), BinaryJoltVerifierError>
    {
        let (mut transcript, _) = self.transcript();
        let challenges = batch.draw_challenges(&mut transcript).unwrap();
        let _ = batch.verify_hosted(
            inputs,
            &self.input_points,
            &challenges,
            &address.output_claims,
            &address.recorded.proof,
            &[],
            &mut transcript,
            &[],
        )?;
        Ok((transcript, challenges))
    }
    /// The verifier's transcript before the terminal batch.
    fn after_address(
        &self,
        address: &AddressProof,
    ) -> (BinaryTranscript, MemoryBytecodeBatchChallenges<F128>) {
        let (mut transcript, challenges) = self
            .verify_address(&self.batch, &self.inputs, address)
            .unwrap();
        self.batch
            .append_output_claims(&mut transcript, &address.output_claims);
        static_columns(&mut transcript);
        (transcript, challenges)
    }
    /// Whether the committed trace opens to `columns` at `rho` and the proved cycle.
    fn opens(
        &self,
        proved: &ProvedFixture,
        rho: &[F128],
        columns: &[F128],
        transcript: &mut BinaryTranscript,
    ) -> bool {
        let opening = BitsOpening {
            geometry: GEOMETRY,
            column_point: rho,
            row_point: &proved.proof.output_points.bits_reduction.columns[0],
            columns,
        };
        let mut twin = recorded_fixture(b"rv64i-bytecode-batches");
        let state = retained(&self.transcript().1, &mut twin);
        TransparentBits::verify_opening(&(), state, &opening, &proved.opening_proof, transcript)
            .is_ok()
    }
    fn transcript(&self) -> (BinaryTranscript, TransparentCommitment) {
        let mut transcript = recorded_fixture(b"rv64i-bytecode-batches");
        let (commitment, _) = TransparentBits::commit(
            &(),
            HashSuite::Sha3_256,
            &Default::default(),
            GEOMETRY,
            TraceOpening::Public,
            self.witness.bits(),
            &mut transcript,
        )
        .unwrap();
        (transcript, commitment)
    }
    fn terminal(
        &self,
        a_bc: Vec<F128>,
        h: [F128; 5],
        address_claim: F128,
    ) -> (
        ReduceCyclesBatchSumchecks<F128>,
        ReduceCyclesBatchInputClaims<F128>,
        ReduceCyclesBatchInputPoints<F128>,
    ) {
        let mirror = ChunkMirror::new(
            self.witness.layout(),
            &a_bc,
            &self.a_ram,
            &self.x,
            self.points.r_3.clone(),
        )
        .unwrap();
        let cycle = BytecodeReadCycle::new(
            self.witness.layout(),
            h,
            a_bc,
            self.points.r_3.clone(),
            self.points.r_4.clone(),
            self.points.r_5.clone(),
        )
        .unwrap();
        let ram = RamRaProduct::new(
            self.witness.layout(),
            self.a_ram.clone(),
            self.points.r_4.clone(),
            self.points.r_5.clone(),
        )
        .unwrap();
        let reduction = BitsReduction::new(
            self.witness.layout(),
            self.points.r_3.clone(),
            self.points.r_5.clone(),
            self.x.clone(),
        )
        .unwrap();
        let input_points = ReduceCyclesBatchInputPoints {
            bytecode_read_cycle: cycle.input_points(),
            ram_ra_product: ram.input_points(),
            bits_reduction: reduction.input_points(),
            chunk_mirror: mirror.input_points(),
        };
        let mut values = [F128::zero(); 5];
        let mut ram_values = [F128::zero(); 2];
        for (j, row) in self.witness.bits().iter().enumerate() {
            let linear = definitions(self.witness.layout(), &self.x, row);
            for u in 0..5 {
                values[u] += eq_index(
                    if u == 4 {
                        &self.points.r_5
                    } else {
                        &self.points.r_3
                    },
                    j,
                )
                .unwrap()
                    * linear[u];
            }
            for (u, p) in [&self.points.r_4, &self.points.r_5].into_iter().enumerate() {
                ram_values[u] += eq_index(p, j).unwrap()
                    * eq_index(&self.a_ram, self.witness.layout().ram_index(row) as usize).unwrap();
            }
        }
        let [variant_bits, pos_ra_0, pos_ra_1, should_branch, inc] = values;
        (
            ReduceCyclesBatchSumchecks {
                bytecode_read_cycle: cycle,
                ram_ra_product: ram,
                bits_reduction: reduction,
                chunk_mirror: mirror,
            },
            ReduceCyclesBatchInputClaims {
                bytecode_read_cycle: BytecodeReadCycleInputClaims { address_claim },
                ram_ra_product: RamRaProductInputClaims {
                    ram_ra_read: ram_values[0],
                    ram_ra_val: ram_values[1],
                },
                bits_reduction: BitsReductionInputClaims {
                    variant_bits,
                    pos_ra_0,
                    pos_ra_1,
                    should_branch,
                    inc,
                    ..Default::default()
                },
                chunk_mirror: ChunkMirrorInputClaims::default(),
            },
            input_points,
        )
    }
    fn prove(&self) -> ProvedFixture {
        let (mut transcript, _) = self.transcript();
        let challenges = self.batch.draw_challenges(&mut transcript).unwrap();
        let address = self
            .batch
            .prove(
                &mut KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
                    &MemoryBytecodeBatchKernels::default(),
                    Box::new(narrow(&self.witness).plane_view()),
                    support::proof_state(&self.preprocessing, &self.witness),
                ),
                &mut SequentialRounds,
                &self.inputs,
                &self.input_points,
                &challenges,
                ClaimRecorder::derived_inputs(),
                &mut transcript,
            )
            .unwrap();
        static_columns(&mut transcript);
        let a_bc = &address.output_points.bytecode_read_address.address_claim;
        let h = column_weights(
            &BytecodeWeights::new(&self.points, &challenges.bytecode_read_address).unwrap(),
            self.witness.bytecode(),
            a_bc,
        );
        let (batch, inputs, input_points) = self.terminal(
            a_bc.clone(),
            h,
            address.output_claims.bytecode_read_address.address_claim,
        );
        let challenges = batch.draw_challenges(&mut transcript).unwrap();
        let proof = batch
            .prove(
                &mut KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
                    &ReduceCyclesBatchKernels::default(),
                    Box::new(narrow(&self.witness).plane_view()),
                    BinaryProofState::for_witness(narrow(&self.witness)).unwrap(),
                ),
                &mut SequentialRounds,
                &inputs,
                &input_points,
                &challenges,
                ClaimRecorder::derived_inputs(),
                &mut transcript,
            )
            .unwrap();
        let rho = transcript.challenge_vector(8).unwrap();
        let opening = BitsOpening {
            geometry: GEOMETRY,
            column_point: &rho,
            row_point: &proof.output_points.bits_reduction.columns[0],
            columns: &proof.output_claims.bits_reduction.columns,
        };
        let mut twin = recorded_fixture(b"rv64i-bytecode-batches");
        let (_, state) = TransparentBits::commit(
            &(),
            HashSuite::Sha3_256,
            &Default::default(),
            opening.geometry,
            TraceOpening::Public,
            self.witness.bits(),
            &mut twin,
        )
        .unwrap();
        let opening_proof = TransparentBits::open(&(), state, &opening, &mut transcript).unwrap();
        ProvedFixture {
            address,
            batch,
            inputs,
            input_points,
            proof,
            transcript,
            opening_proof,
            rho,
        }
    }
}

fn cycle_weights(p: &BytecodeReadPoints<F128>, j: usize) -> [F128; 5] {
    [
        eq_index(&p.r_3, j).unwrap(),
        eq_index(&p.r_4, j).unwrap(),
        eq_index(&p.r_5, j).unwrap(),
        F128::from_u64(u64::from(j == 0)),
        next(&p.r_3, &cube(j, p.r_3.len())).unwrap(),
    ]
}
fn chunk_value(desc: Chunk, p: &[F128], row: &BitsRow) -> F128 {
    let zero = eq_index(p, 0).unwrap();
    zero + (1..=desc.indicators())
        .map(|k| (eq_index(p, k).unwrap() + zero) * bit(row, usize::from(desc.start()) + k - 1))
        .sum::<F128>()
}

/// Direct per-cycle evaluations of the five committed functionals.
fn definitions(layout: &Layout, x: &[F128], row: &BitsRow) -> [F128; 5] {
    let mut values = [F128::zero(); 5];
    for y in 0..64 {
        let v = eq_index(&x[..6], y).unwrap() * bit(row, y);
        values[0] += eq_index(&x[6..10], 8).unwrap() * v;
        values[4] += v;
    }
    for y in layout.variant_columns() {
        values[0] += eq_index(&x[..10], 512 + y).unwrap() * bit(row, y);
    }
    for (d, ch) in layout.pos_ra().into_iter().enumerate() {
        let p = &x[6 + 3 * d..9 + 3 * d];
        values[1 + d] = chunk_value(ch, p, row);
    }
    values[3] = bit(row, layout.should_branch());
    values
}

mod batches;
mod definitions;
mod weights;
