//! Test-only forged-stage proof builders that run honest prover stages up to a
//! target batch and emit the real witness's compressed rounds at that batch
//! without bypassing any production prover self-check.
#![expect(
    dead_code,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "shared test support only compiled by integration and unit tests"
)]

#[path = "forged/standalone.rs"]
mod standalone;

#[expect(
    unused_imports,
    reason = "each test target uses a subset of forged helpers"
)]
pub use standalone::{
    assert_honest_prefix_passes_batch, assert_semantic_batch_rejection, nonhalt_through_bytecode,
    outer_with_straddle_loads,
};

use binary_jolt_arith::{BytecodeColumn, SHEET_COLUMNS};
use binary_jolt_kernels::link::PendingFolds;
use binary_jolt_kernels::memory::{CycleWeights, RowWeight};
use binary_jolt_kernels::pair_sum::{BytecodePairs, PairSelector};
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::optimized::lane::SpartanOuterLanePrepare;
use binary_jolt_prover::optimized::mirror::ChunkMirrorPrepare;
use binary_jolt_prover::optimized::tail::{
    BitsReductionPrepare, BytecodeReadCyclePrepare, RamRaProductPrepare,
};
use binary_jolt_prover::optimized::val::{RamValEvaluationPrepare, RegistersValEvaluationPrepare};
use binary_jolt_prover::plane::{BinaryWitnessView, DigitWord};
use binary_jolt_prover::prover::backend::{
    CpuKernels, MemoryBytecodeInputs, MemoryReadInputs, MemoryValueInputs, ProvingBackend,
    ReduceCyclesInputs,
};
use binary_jolt_prover::prover::CpuBackend;
use binary_jolt_prover::public_tables::bytecode_tables;
use binary_jolt_prover::recorder::StreamRecorder;
use binary_jolt_prover::stages::hosted::{HostedProver, HostedRecorder, SharedFold};
use binary_jolt_prover::stages::{memory, spartan};
use binary_jolt_prover::state::{BinaryProofState, Host, TakeHosted, WithState};
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::proof::BitsColumns;
use binary_jolt_verifier::public::bytecode::{packed_bytecode_columns, HaltSuccessor};
use binary_jolt_verifier::stages::memory::bytecode::Output as MemoryBytecodeBatchOutput;
use binary_jolt_verifier::stages::memory::read::Output as MemoryReadBatchOutput;
use binary_jolt_verifier::stages::memory::value::{
    MemoryValueBatchOutputClaims, Output as MemoryValueBatchOutput,
};
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_verifier::stages::reduce::cycles::{
    Output as ReduceCyclesBatchOutput, ReduceCyclesBatchOutputClaims,
};
use binary_jolt_verifier::stages::spartan::lane::{
    Output as SpartanOuterBatchOutput, SpartanLaneBatchInputClaims,
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::{One, Zero, F128};
use jolt_kernels::{BoxedSumcheckGroup, KernelError, PrepareKernelWithPlane, ProverInputs};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    prove_batch, prove_batch_with_groups, BatchPrelude, GroupMemberInput, GroupedRounds,
    ProveRounds, RoundGroup, RoundGroupKey, RoundGroupMember, RoundLabels, RoundMember,
    SequentialRounds, SumcheckError, SumcheckRecorder,
};
use std::cell::{Cell, RefCell};
use std::io::Error as IoError;

fn run_grouped_forged<T: PreparedTranscript, D: DigitWord, R: SumcheckRecorder<F128>>(
    prelude: &BatchPrelude<F128>,
    provers: &mut [&mut dyn ProveRounds<F128>],
    mut groups: Vec<BoxedSumcheckGroup<F128, BinaryProofState<D>>>,
    recorder: &mut R,
    transcript: &mut T,
) -> Result<(), BinaryJoltProverError> {
    let mut wrapped_members: Vec<DishonestRounds<'_>> = provers
        .iter_mut()
        .map(|p| DishonestRounds(&mut **p))
        .collect();
    let mut members: Vec<RoundMember<'_, F128>> = wrapped_members
        .iter_mut()
        .map(|rounds| RoundMember {
            rounds,
            labels: RoundLabels::NONE,
        })
        .collect();
    let mut wrapped_groups: Vec<DishonestGroup<'_>> = groups
        .iter_mut()
        .map(|g| DishonestGroup(&mut **g as &mut dyn GroupedRounds<F128>))
        .collect();
    let mut registrations: Vec<RoundGroup<'_, F128>> = wrapped_groups
        .iter_mut()
        .map(|g| RoundGroup {
            rounds: g as &mut dyn GroupedRounds<F128>,
            labels: RoundLabels::NONE,
        })
        .collect();
    let _proved = prove_batch_with_groups(
        prelude,
        &mut members,
        &mut registrations,
        &mut SequentialRounds,
        recorder,
        transcript,
    )
    .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    Ok(())
}

fn adjust_linear(
    polynomial: UnivariatePoly<F128>,
    actual: F128,
    claim: F128,
) -> UnivariatePoly<F128> {
    if actual == claim {
        return polynomial;
    }
    let mut coefficients = polynomial.into_coefficients();
    coefficients.resize(coefficients.len().max(2), F128::zero());
    coefficients[1] += actual + claim;
    UnivariatePoly::new(coefficients)
}

/// Runs a genuine sumcheck kernel while concealing only failed round-sum
/// equalities by adjusting the linear term (omitted on the compressed wire).
struct DishonestRounds<'a>(&'a mut dyn ProveRounds<F128>);

impl ProveRounds<F128> for DishonestRounds<'_> {
    fn num_rounds(&self) -> usize {
        self.0.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match self.0.prove_round(bind, round, claim) {
            Ok(polynomial) => {
                let sum = polynomial.evaluate(F128::zero()) + polynomial.evaluate(F128::one());
                Ok(adjust_linear(polynomial, sum, claim))
            }
            Err(SumcheckError::RoundCheckFailed { actual, .. }) => {
                let polynomial = self.0.prove_round(None, round, actual)?;
                Ok(adjust_linear(polynomial, actual, claim))
            }
            Err(error) => Err(error),
        }
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.0.finish_rounds(bind)
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        self.0.round_group()
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
    ) -> Result<(), SumcheckError<F128>> {
        self.0.accept_group_round(bind, round)
    }
    fn accept_group_finish(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.0.accept_group_finish(bind)
    }
}

struct DishonestGroup<'a>(&'a mut dyn GroupedRounds<F128>);

impl GroupedRounds<F128> for DishonestGroup<'_> {
    fn key(&self) -> &RoundGroupKey {
        self.0.key()
    }
    fn configure(&mut self, members: &[GroupMemberInput<F128>]) -> Result<(), SumcheckError<F128>> {
        self.0.configure(members)
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match self.0.prove_round(bind, round, claim) {
            Ok(polynomial) => {
                let sum = polynomial.evaluate(F128::zero()) + polynomial.evaluate(F128::one());
                Ok(adjust_linear(polynomial, sum, claim))
            }
            Err(SumcheckError::RoundCheckFailed { actual, .. }) => {
                let polynomial = self.0.prove_round(None, round, actual)?;
                Ok(adjust_linear(polynomial, actual, claim))
            }
            Err(error) => Err(error),
        }
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.0.finish_rounds(bind)
    }
    fn final_native_claim(&self, slot: usize) -> Result<F128, SumcheckError<F128>> {
        self.0.final_native_claim(slot)
    }
}

struct ForgedBytecodeAddress {
    core: BytecodePairs,
    initial: Option<F128>,
    point: Vec<F128>,
}

impl ProveRounds<F128> for ForgedBytecodeAddress {
    fn num_rounds(&self) -> usize {
        self.core.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let claim = self.initial.take().unwrap_or(previous_claim);
        let polynomial = self.core.prove_round(bind, round, claim)?;
        if let Some(value) = bind {
            self.point.push(value);
        }
        Ok(adjust_linear(polynomial, claim, previous_claim))
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.finish_rounds(bind)?;
        self.point.push(bind);
        Ok(())
    }
}

struct DishonestHosted(Box<dyn HostedProver>);

impl ProveRounds<F128> for DishonestHosted {
    fn num_rounds(&self) -> usize {
        self.0.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        DishonestRounds(&mut *self.0).prove_round(bind, round, claim)
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.0.finish_rounds(bind)
    }
}

impl HostedProver for DishonestHosted {
    fn degrees(&self) -> &[usize] {
        self.0.degrees()
    }
    fn serial_group(&self) -> Option<&RoundGroupKey> {
        self.0.serial_group()
    }
    fn pending_folds(&self) -> PendingFolds<'_> {
        self.0.pending_folds()
    }
    fn shared_folds(&self) -> Vec<&dyn SharedFold> {
        self.0.shared_folds()
    }
    fn input_claim(&self) -> F128 {
        self.0.input_claim()
    }
    fn absorbs_input(&self) -> bool {
        self.0.absorbs_input()
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        self.0.output_claims()
    }
    fn append_output_claims(
        &self,
        wire: &[F128],
        native_inc: Option<F128>,
        outputs: &mut Vec<F128>,
    ) -> Result<(), SumcheckError<F128>> {
        self.0.append_output_claims(wire, native_inc, outputs)
    }
    fn exits(&self) -> bool {
        self.0.exits()
    }
    #[cfg(not(target_os = "zkvm"))]
    fn exit_share(&self, point: &[F128]) -> Result<Vec<F128>, SumcheckError<F128>> {
        self.0.exit_share(point)
    }
}

fn wrap_hosted(members: Vec<Box<dyn HostedProver>>) -> Vec<Box<dyn HostedProver>> {
    members
        .into_iter()
        .map(|member| Box::new(DishonestHosted(member)) as Box<dyn HostedProver>)
        .collect()
}

fn forged_stop() -> BinaryJoltProverError {
    BinaryJoltProverError::Device(Box::new(IoError::other("forged stage captured")))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ForgedStage {
    Outer,
    MemoryRead,
    MemoryValue,
    MemoryBytecode,
    ReduceCycles,
}

/// Delegates honest stages to `CpuBackend` and captures the proof stream at the
/// configured target stage using genuine witness kernels without prover checks.
pub struct ForgedBackend {
    target: ForgedStage,
    armed: Cell<bool>,
    captured: RefCell<Option<Vec<u8>>>,
}

impl ForgedBackend {
    pub fn new(target: ForgedStage) -> Self {
        Self {
            target,
            armed: Cell::new(true),
            captured: RefCell::new(None),
        }
    }
    pub fn disarmed(target: ForgedStage) -> Self {
        Self {
            target,
            armed: Cell::new(false),
            captured: RefCell::new(None),
        }
    }
    pub fn arm(&self) {
        self.armed.set(true);
    }
    fn is_target(&self, stage: ForgedStage) -> bool {
        self.armed.get() && self.target == stage
    }
    pub fn outer() -> Self {
        Self::new(ForgedStage::Outer)
    }
    pub fn memory_read() -> Self {
        Self::new(ForgedStage::MemoryRead)
    }
    pub fn memory_value() -> Self {
        Self::new(ForgedStage::MemoryValue)
    }
    pub fn memory_bytecode() -> Self {
        Self::new(ForgedStage::MemoryBytecode)
    }
    pub fn reduce_cycles() -> Self {
        Self::new(ForgedStage::ReduceCycles)
    }
    pub fn take_proof(&self) -> Vec<u8> {
        self.captured.borrow_mut().take().unwrap()
    }
    fn capture(&self, wire: &mut Wire) -> BinaryJoltProverError {
        *self.captured.borrow_mut() = Some(std::mem::take(wire).into_bytes());
        forged_stop()
    }
}

fn emit_forged_outer<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    witness: BinaryWitnessView<'_>,
    transcript: &mut T,
    vectors: &mut VectorProver,
    wire: &mut Wire,
) -> Result<(), BinaryJoltProverError> {
    let (batch, challenges) = spartan::lane::draw(
        checked,
        transcript,
        &mut vectors.writing(|word| wire.append("spartan.f2", "nonce", &word.to_le_bytes())),
    )?;
    let hosted = wrap_hosted(
        kernels
            .apply_state(TakeHosted(Host::Outer))
            .map_err(|error| BinaryJoltProverError::Prover(error.into()))?,
    );
    let mut recorder = HostedRecorder::stream(
        StreamRecorder::new(wire, "spartan.outer").derived_inputs(),
        hosted,
    );
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let input_points = batch.empty_input_points();
    let (prelude, _) = batch
        .begin_batch(&inputs, &challenges, &mut recorder, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    recorder
        .schedule(&prelude, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut kernel = kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            SpartanOuterLanePrepare.prepare_with_plane(
                session,
                witness,
                ProverInputs {
                    relation: &batch.spartan_outer,
                    claims: &inputs.spartan_outer,
                    points: &input_points.spartan_outer,
                    challenges: &challenges.spartan_outer,
                },
            )
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let _proved = prove_batch(
        &prelude,
        &mut [&mut DishonestRounds(&mut *kernel)],
        &mut SequentialRounds,
        &mut recorder,
        transcript,
    )
    .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let values = kernel
        .output_claims(&inputs.spartan_outer)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let claims = binary_jolt_verifier::stages::spartan::lane::verify::expand(&values);
    let _ = recorder
        .finish_hosted(&batch.opening_values(&claims), None, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    Ok(())
}

fn emit_forged_memory_value<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, wire): (&mut T, &mut Wire),
    inputs: MemoryValueInputs<'_>,
) -> Result<(), BinaryJoltProverError> {
    let prepared = binary_jolt_verifier::stages::memory::value::verify::from_upstream(
        checked,
        inputs.router_slots,
        inputs.memory_read,
        inputs.memory_image,
        inputs.snapshots,
        inputs.advice,
        memory::value::evaluate_words,
    )
    .map_err(BinaryJoltVerifierError::from)?;
    let batch = prepared.batch;
    let challenges = batch
        .draw_ordered_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    let after_ram_ra = 4 + 2 * usize::from(batch.registers_val_evaluation.has_pair_writes());
    let mut recorder = StreamRecorder::new(wire, "memory.value")
        .derived_inputs()
        .derived_outputs(after_ram_ra..after_ram_ra + 2);
    let (prelude, _) = batch
        .begin_batch(&prepared.claims, &challenges, &mut recorder, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut regs = kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            RegistersValEvaluationPrepare.prepare_with_plane(
                session,
                inputs.witness,
                ProverInputs {
                    relation: &batch.registers_val_evaluation,
                    claims: &prepared.claims.registers_val_evaluation,
                    points: &prepared.points.registers_val_evaluation,
                    challenges: &challenges.registers_val_evaluation,
                },
            )
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut ram = kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            RamValEvaluationPrepare.prepare_with_plane(
                session,
                inputs.witness,
                ProverInputs {
                    relation: &batch.ram_val_evaluation,
                    claims: &prepared.claims.ram_val_evaluation,
                    points: &prepared.points.ram_val_evaluation,
                    challenges: &challenges.ram_val_evaluation,
                },
            )
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut groups: Vec<BoxedSumcheckGroup<F128, BinaryProofState<D>>> = Vec::new();
    kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            if let Some(group) = regs.take_round_group(session)? {
                groups.push(group);
            }
            if let Some(group) = ram.take_round_group(session)? {
                groups.push(group);
            }
            Ok::<_, KernelError<F128>>(())
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    run_grouped_forged(
        &prelude,
        &mut [&mut *regs as &mut dyn ProveRounds<F128>, &mut *ram],
        groups,
        &mut recorder,
        transcript,
    )?;
    let reg_out = regs
        .output_claims(&prepared.claims.registers_val_evaluation)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let ram_out = ram
        .output_claims(&prepared.claims.ram_val_evaluation)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let port_wa = ram_out.port_wa.clone();
    let claims = MemoryValueBatchOutputClaims {
        registers_val_evaluation: reg_out,
        ram_val_evaluation: ram_out,
    };
    let _ = recorder
        .finish(&claims.native_values(), transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    for value in &port_wa {
        wire.append("memory.value.wa", "output", &value.to_raw().to_le_bytes());
        transcript.append(value);
    }
    Ok(())
}

pub(crate) fn emit_forged_memory_bytecode<
    S: BitsCommitmentScheme,
    T: PreparedTranscript,
    D: DigitWord,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, wire): (&mut T, &mut Wire),
    inputs: MemoryBytecodeInputs<'_>,
    host: impl FnOnce(&mut T, &mut CpuKernels<'_, D>, &mut Wire) -> Result<(), BinaryJoltProverError>,
) -> Result<(), BinaryJoltProverError> {
    let committed = checked.preprocessing().key().is_some();
    if !committed
        && !checked.role().has_output()
        && !HaltSuccessor::ends_at(
            inputs.witness.bytecode(),
            checked.final_pc(),
            checked.statement().device.panic,
        )
    {
        // Public verifier rejects at check_public_halt before reading any bytecode rounds.
        return Ok(());
    }
    let prepared = binary_jolt_verifier::stages::memory::bytecode::verify::from_upstream(
        checked,
        inputs.router_slots,
        inputs.router_cycles,
        inputs.memory_read,
        inputs.memory_value,
        inputs.bigint_lanes,
    )?;
    let batch = prepared.batch;
    let challenges = batch
        .draw_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    host(transcript, kernels, wire)?;
    let hosted = wrap_hosted(
        kernels
            .apply_state(TakeHosted(Host::Bytecode))
            .map_err(|error| BinaryJoltProverError::Prover(error.into()))?,
    );
    let inner = StreamRecorder::new(wire, "memory.bytecode").derived_inputs();
    let inner = if committed {
        inner
    } else {
        inner.skip_outputs(1..1 + SHEET_COLUMNS)
    };
    let mut recorder = HostedRecorder::stream(inner, hosted);
    let (prelude, _) = batch
        .begin_batch(&prepared.claims, &challenges, &mut recorder, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    recorder
        .schedule(&prelude, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let relation = &batch.bytecode_read_address;
    let points = relation.public_points();
    let bc_challenges = &challenges.bytecode_read_address;
    let cycles = inputs.witness.cycle_count();
    let k_size = 1usize << inputs.witness.layout().log_K_bytecode();
    let w_router = CycleWeights::new(cycles, RowWeight::Eq(&points.r_3)).unwrap();
    let w_read = CycleWeights::new(cycles, RowWeight::Eq(&points.r_4)).unwrap();
    let w_val = CycleWeights::new(cycles, RowWeight::Eq(&points.r_5)).unwrap();
    let w_next =
        CycleWeights::scaled(cycles, RowWeight::Next(&points.r_3), bc_challenges.next).unwrap();
    let mut router = vec![F128::zero(); k_size];
    let mut read = vec![F128::zero(); k_size];
    let mut val = vec![F128::zero(); k_size];
    let mut pc = vec![F128::zero(); k_size];
    let mut encoded_bytecode = Vec::new();
    kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            if let Some(rows) = session.encoded_bytecode() {
                encoded_bytecode = rows.to_vec();
            }
            let reader = session.cycle_reader(inputs.witness)?;
            for cycle in 0..cycles {
                let idx = reader.bytecode_index(cycle).unwrap() as usize;
                router[idx] += w_router.value(cycle);
                read[idx] += w_read.value(cycle);
                val[idx] += w_val.value(cycle);
                pc[idx] += w_next.value(cycle);
                if cycle == 0 {
                    pc[idx] += bc_challenges.entry;
                }
            }
            Ok::<_, KernelError<F128>>(())
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let bytecode = inputs.witness.bytecode();
    let [h_router, h_read, h_val, h_pc] = bytecode_tables(bytecode, relation, bc_challenges)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let pairs = vec![(h_router, router), (h_read, read), (h_val, val), (h_pc, pc)];
    let index = relation
        .final_index()
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let factor = bc_challenges.kappa;
    let valid: Vec<F128> = match relation.halt() {
        Some(panic) => bytecode
            .rows()
            .iter()
            .map(|row| F128::from_raw(u128::from(HaltSuccessor::row_value(row, panic))))
            .collect(),
        None => bytecode
            .rows()
            .iter()
            .map(|row| F128::from_raw(u128::from(row.column(BytecodeColumn::Valid))))
            .collect(),
    };
    let native_sum: F128 = pairs
        .iter()
        .flat_map(|(h, r)| h.iter().zip(r))
        .map(|(h, r)| *h * *r)
        .sum();
    let actual_sum = native_sum + factor * valid[index];
    let core = BytecodePairs::new(pairs, valid, PairSelector { index, factor })
        .map_err(|e| BinaryJoltProverError::Prover(KernelError::backend(e).into()))?;
    let mut kernel = ForgedBytecodeAddress {
        core,
        initial: Some(actual_sum),
        point: Vec::with_capacity(inputs.witness.layout().log_K_bytecode()),
    };
    let _proved = prove_batch(
        &prelude,
        &mut [&mut kernel],
        &mut SequentialRounds,
        &mut recorder,
        transcript,
    )
    .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let terminal = kernel.core.final_values().unwrap();
    let address_claim: F128 = terminal.values().iter().map(|(h, r)| *h * *r).sum();
    let columns = packed_bytecode_columns(
        &encoded_bytecode,
        &kernel.point,
        inputs.witness.layout().configuration(),
    )
    .unwrap();
    let mut opening = Vec::with_capacity(1 + SHEET_COLUMNS);
    opening.push(address_claim);
    opening.extend_from_slice(&columns);
    let _ = recorder
        .finish_hosted(&opening, None, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    Ok(())
}

fn emit_forged_reduce_cycles<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut CpuKernels<'_, D>,
    (transcript, wire): (&mut T, &mut Wire),
    inputs: ReduceCyclesInputs<'_>,
    families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
    host: impl FnOnce(
        Vec<TensorClaim>,
        &mut T,
        &mut CpuKernels<'_, D>,
    ) -> Result<(), BinaryJoltProverError>,
) -> Result<(), BinaryJoltProverError> {
    let prepared = binary_jolt_verifier::stages::reduce::cycles::verify::from_upstream(
        checked,
        inputs.router_slots,
        inputs.router_cycles,
        inputs.memory_read,
        inputs.memory_value,
        inputs.memory_bytecode,
    )?
    .with_bridge(inputs.bridge);
    let family_claims = families(transcript)?;
    let batch = prepared.batch;
    let challenges = batch
        .draw_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    host(family_claims, transcript, kernels)?;
    let hosted = wrap_hosted(
        kernels
            .apply_state(TakeHosted(Host::Reduction))
            .map_err(|error| BinaryJoltProverError::Prover(error.into()))?,
    );
    let mut recorder = HostedRecorder::stream(
        StreamRecorder::new(wire, "reduce.cycles").derived_inputs(),
        hosted,
    );
    let (prelude, _) = batch
        .begin_batch(&prepared.claims, &challenges, &mut recorder, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    recorder
        .schedule(&prelude, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut k0 = kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            BytecodeReadCyclePrepare.prepare_with_plane(
                session,
                inputs.witness,
                ProverInputs {
                    relation: &batch.bytecode_read_cycle,
                    claims: &prepared.claims.bytecode_read_cycle,
                    points: &prepared.points.bytecode_read_cycle,
                    challenges: &challenges.bytecode_read_cycle,
                },
            )
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut k1 = kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            RamRaProductPrepare.prepare_with_plane(
                session,
                inputs.witness,
                ProverInputs {
                    relation: &batch.ram_ra_product,
                    claims: &prepared.claims.ram_ra_product,
                    points: &prepared.points.ram_ra_product,
                    challenges: &challenges.ram_ra_product,
                },
            )
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut k2 = kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            BitsReductionPrepare.prepare_with_plane(
                session,
                inputs.witness,
                ProverInputs {
                    relation: &batch.bits_reduction,
                    claims: &prepared.claims.bits_reduction,
                    points: &prepared.points.bits_reduction,
                    challenges: &challenges.bits_reduction,
                },
            )
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut k3 = kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            ChunkMirrorPrepare.prepare_with_plane(
                session,
                inputs.witness,
                ProverInputs {
                    relation: &batch.chunk_mirror,
                    claims: &prepared.claims.chunk_mirror,
                    points: &prepared.points.chunk_mirror,
                    challenges: &challenges.chunk_mirror,
                },
            )
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let mut groups: Vec<BoxedSumcheckGroup<F128, BinaryProofState<D>>> = Vec::new();
    kernels
        .apply_state(WithState(|session: &mut BinaryProofState<D>| {
            for group in [
                k0.take_round_group(session)?,
                k1.take_round_group(session)?,
                k2.take_round_group(session)?,
                k3.take_round_group(session)?,
            ]
            .into_iter()
            .flatten()
            {
                groups.push(group);
            }
            Ok::<_, KernelError<F128>>(())
        }))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    run_grouped_forged(
        &prelude,
        &mut [
            &mut *k0 as &mut dyn ProveRounds<F128>,
            &mut *k1,
            &mut *k2,
            &mut *k3,
        ],
        groups,
        &mut recorder,
        transcript,
    )?;
    let c0 = k0
        .output_claims(&prepared.claims.bytecode_read_cycle)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let c1 = k1
        .output_claims(&prepared.claims.ram_ra_product)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let c2 = k2
        .output_claims(&prepared.claims.bits_reduction)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let c3 = k3
        .output_claims(&prepared.claims.chunk_mirror)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    let claims = ReduceCyclesBatchOutputClaims {
        bytecode_read_cycle: c0,
        ram_ra_product: c1,
        bits_reduction: c2,
        chunk_mirror: c3,
    };
    let _ = recorder
        .finish_hosted(&batch.opening_values(&claims), None, transcript)
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    Ok(())
}

impl ProvingBackend for ForgedBackend {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }
    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn outer_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        witness: BinaryWitnessView<'_>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut Wire,
    ) -> Result<SpartanOuterBatchOutput, BinaryJoltProverError> {
        if !self.is_target(ForgedStage::Outer) {
            return CpuBackend.outer_stream(checked, kernels, witness, transcript, vectors, wire);
        }
        emit_forged_outer(checked, kernels, witness, transcript, vectors, wire)?;
        Err(self.capture(wire))
    }

    fn memory_read_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut VectorProver, &mut Wire),
        inputs: MemoryReadInputs<'_>,
    ) -> Result<MemoryReadBatchOutput, BinaryJoltProverError> {
        if !self.is_target(ForgedStage::MemoryRead) {
            return CpuBackend.memory_read_stream(checked, kernels, channels, inputs);
        }
        let (transcript, vectors, wire) = channels;
        standalone::emit_forged_memory_read(checked, kernels, (transcript, vectors, wire), inputs)?;
        Err(self.capture(wire))
    }

    fn memory_value_stream<S: BitsCommitmentProver, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut Wire),
        inputs: MemoryValueInputs<'_>,
    ) -> Result<MemoryValueBatchOutput, BinaryJoltProverError> {
        if !self.is_target(ForgedStage::MemoryValue) {
            return CpuBackend.memory_value_stream(checked, kernels, channels, inputs);
        }
        let (transcript, wire) = channels;
        emit_forged_memory_value(checked, kernels, (transcript, wire), inputs)?;
        Err(self.capture(wire))
    }

    fn memory_bytecode_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut Wire),
        inputs: MemoryBytecodeInputs<'_>,
        host: impl FnOnce(
            &mut T,
            &mut CpuKernels<'_, D>,
            &mut Wire,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<MemoryBytecodeBatchOutput, BinaryJoltProverError> {
        if !self.is_target(ForgedStage::MemoryBytecode) {
            return CpuBackend.memory_bytecode_stream(checked, kernels, channels, inputs, host);
        }
        let (transcript, wire) = channels;
        emit_forged_memory_bytecode(checked, kernels, (transcript, wire), inputs, host)?;
        Err(self.capture(wire))
    }

    fn reduce_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut Wire),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BitsColumns, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        if !self.is_target(ForgedStage::ReduceCycles) {
            return CpuBackend
                .reduce_cycles_stream(checked, kernels, channels, inputs, families, host);
        }
        let (transcript, wire) = channels;
        emit_forged_reduce_cycles(checked, kernels, (transcript, wire), inputs, families, host)?;
        Err(self.capture(wire))
    }
}
