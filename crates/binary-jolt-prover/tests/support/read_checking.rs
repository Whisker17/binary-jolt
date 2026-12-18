//! Helpers shared by `tests/read_checking.rs` and its crate-private fixtures.
use super::support;
use super::support::narrow;
use binary_jolt_arith::Layout;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::key::StaticBytecode;
use binary_jolt_prover::plane::BinaryJoltPlane;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::recorder::ClaimRecorder;
use binary_jolt_prover::stages::{Proved, StageProver};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_prover::{
    plane::BinaryJoltWitness,
    stages::memory::read::{MemoryReadBatchKernels, MemoryReadBatchSumchecks},
};
use binary_jolt_verifier::transcript::RecordedTranscript;
use binary_jolt_verifier::{
    claims::{
        ram::read_checking::RamReadCheckingInputClaims,
        registers_read_checking::RegistersReadCheckingInputClaims,
    },
    points::to_high_to_low,
    stages::memory::read::verify::{
        MemoryReadBatchChallenges, MemoryReadBatchInputClaims, MemoryReadBatchInputPoints,
    },
    statement::Statement,
};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_field::{One, Ring, Zero, F128};
use jolt_kernels::KernelContext;
use jolt_poly::Polynomial;
use jolt_program::preprocess::PublicIoMemory;
use jolt_prover::ProverError;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_sumcheck::SequentialRounds;
use jolt_transcript::FieldTranscript;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::{collections::BTreeMap, sync::Arc};

pub(super) type BinaryTranscript = RecordedTranscript;

pub(super) type StageProof =
    Proved<F128, MemoryReadBatchSumchecks<F128>, CompressedSumcheckProof<F128>>;

pub(super) fn point(rng: &mut StdRng, n: usize) -> Vec<F128> {
    (0..n).map(|_| F128::from_raw(rng.gen())).collect()
}

pub(super) fn basis(point: &[F128], index: usize) -> F128 {
    point
        .iter()
        .enumerate()
        .map(|(i, r)| {
            if (index >> i) & 1 == 1 {
                *r
            } else {
                F128::one() + *r
            }
        })
        .product()
}

pub(super) fn word(word: u64, bit: &[F128]) -> F128 {
    Polynomial::new((0..64).map(|i| F128::from_u64((word >> i) & 1)).collect())
        .evaluate(&to_high_to_low(bit))
}

pub(super) struct Fixture {
    pub(super) statement: Statement,
    pub(super) preprocessing: ProverPreprocessing<TransparentBits>,
    pub(super) witness: BinaryJoltWitness,
    pub(super) bit: Vec<F128>,
    pub(super) r3: Vec<F128>,
}

impl Fixture {
    pub(super) fn new(t: usize) -> Self {
        let (mut statement, preprocessing, source) = support::counting_loop();
        let m = &statement.device.memory_layout;
        statement.device.memory_layout = MemoryLayout::try_new(&MemoryConfig {
            max_input_size: m.max_input_size,
            max_output_size: m.max_output_size,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 0,
            program_size: Some(m.program_size),
        })
        .unwrap();
        let layout = Layout::new(
            source.layout().log_K_bytecode(),
            6,
            source.layout().lowest_address(),
        )
        .unwrap();
        let witness = BinaryJoltWitness::synthetic(
            0x3412,
            layout,
            StaticBytecode::new(Arc::clone(source.bytecode())).unwrap(),
            &statement.device.memory_layout,
            source.initial_ram().to_vec(),
            t,
        )
        .unwrap();
        let mut ram: BTreeMap<_, _> = witness.initial_ram().iter().copied().collect();
        for bits in witness.bits().iter() {
            let row = &witness.bytecode().rows()[witness.layout().bytecode_index(bits) as usize];
            if row.variant.unwrap().is_store() {
                *ram.entry(witness.layout().ram_index(bits)).or_default() ^=
                    witness.layout().inc(bits);
            }
        }
        let output = statement
            .device
            .memory_layout
            .remapped_word_address(statement.device.memory_layout.output_start)
            .unwrap();
        statement.device.outputs = ram
            .get(&output)
            .copied()
            .unwrap_or(0)
            .to_le_bytes()
            .to_vec();
        let mut rng = StdRng::seed_from_u64(0x0004_6128);
        Self {
            statement,
            preprocessing,
            witness,
            bit: point(&mut rng, 6),
            r3: point(&mut rng, t),
        }
    }
    pub(super) fn batch(
        &self,
        statement: &Statement,
    ) -> (
        MemoryReadBatchSumchecks<F128>,
        MemoryReadBatchChallenges<F128>,
        BinaryTranscript,
    ) {
        let mut transcript =
            binary_jolt_verifier::transcript::recorded_fixture(b"rv64i-stage4-fixture");
        let batch = MemoryReadBatchSumchecks::new(
            self.witness.layout(),
            self.bit.clone(),
            self.r3.clone(),
            PublicIoMemory::new(&statement.device).unwrap(),
            transcript
                .challenge_vector(self.witness.layout().log_K_ram())
                .unwrap(),
        )
        .unwrap();
        let challenges = batch.draw_challenges(&mut transcript).unwrap();
        (batch, challenges, transcript)
    }
    pub(super) fn inputs(&self, witness: &BinaryJoltWitness) -> MemoryReadBatchInputClaims<F128> {
        let mut values = [F128::zero(); 4];
        for j in 0..witness.cycle_count() {
            let w = witness.cycle_words(j).unwrap();
            for (value, raw) in
                values
                    .iter_mut()
                    .zip([w.rs1_value, w.rs2_value, w.rd_pre_value, w.ram_read_value])
            {
                *value += basis(&self.r3, j) * word(raw, &self.bit);
            }
        }
        MemoryReadBatchInputClaims {
            registers_read_checking: RegistersReadCheckingInputClaims {
                rs1_value: values[0],
                rs2_value: values[1],
                rd_pre_value: values[2],
                ..Default::default()
            },
            ram_read_checking: RamReadCheckingInputClaims {
                ram_read_value: values[3],
            },
            ram_output_check: Some(Default::default()),
        }
    }
    pub(super) fn input_points(
        batch: &MemoryReadBatchSumchecks<F128>,
    ) -> MemoryReadBatchInputPoints<F128> {
        MemoryReadBatchInputPoints {
            registers_read_checking: batch.registers_read_checking.input_points(),
            ram_read_checking: batch.ram_read_checking.input_points(),
            ram_output_check: Some(Default::default()),
        }
    }
    pub(super) fn prove(
        &self,
        witness: &BinaryJoltWitness,
    ) -> Result<(StageProof, BinaryTranscript), ProverError<F128>> {
        let (batch, challenges, mut transcript) = self.batch(&self.statement);
        let proof = batch.prove(
            &mut KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
                &MemoryReadBatchKernels::default(),
                Box::new(narrow(witness).plane_view()),
                BinaryProofState::for_witness(narrow(witness)).unwrap(),
            ),
            &mut SequentialRounds,
            &self.inputs(witness),
            &Self::input_points(&batch),
            &challenges,
            ClaimRecorder::derived_inputs(),
            &mut transcript,
        )?;
        Ok((proof, transcript))
    }
}
