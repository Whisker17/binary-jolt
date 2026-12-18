//! RAM protection on unadvised proofs: the verifier keeps every code, canary
//! and input word at its initial value.
#![expect(
    clippy::unwrap_used,
    reason = "invalid proof fixture construction fails the test"
)]
use super::advice::{address, asm};
use crate::forged::{
    assert_honest_prefix_passes_batch, assert_semantic_batch_rejection, ForgedBackend,
};
use binary_jolt_arith::{Configuration, Layout, Stride};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::optimized::source::SourcePreparation;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{prove, prove_admitted_in, ProverPreprocessing};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Program};
use binary_jolt_verifier::program::MachineConfig;
use binary_jolt_verifier::proof::inspect;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::RecordedTranscript;
use binary_jolt_verifier::verifier::{replay_bytes, verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use std::sync::Arc;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// `jal x0, 0`: a code row the key protects and the program never runs.
const PAD: u32 = 0x6f;

/// The first word after the text, below which the code cases fit.
const AFTER_TEXT: u64 = RAM_START_ADDRESS + 0x40;

struct Run {
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    witness: BinaryJoltWitness,
}

impl Run {
    /// Traces `words` through the honest tracer under the memory `alias`
    /// returns, then keys them with `pad` more code rows after the text and
    /// proves under the key's layout. Each alias keeps the lowest address and
    /// the I/O end, so the trace's word indices hold under the key.
    fn new(words: &[u32], pad: usize, alias: impl FnOnce(&MemoryLayout) -> MemoryConfig) -> Self {
        let configuration = Configuration::RV64I;
        let keyed: Vec<u32> = words.iter().copied().chain([PAD].repeat(pad)).collect();
        let key = preprocess(&keyed);
        let traced = preprocess(words);
        let memory = MemoryLayout::try_new(&key.memory_config).unwrap();
        let source_config = alias(&memory);
        let source_memory = MemoryLayout::try_new(&source_config).unwrap();
        assert_eq!(
            source_memory.get_lowest_address(),
            memory.get_lowest_address()
        );
        assert_eq!(source_memory.io_end, memory.io_end);
        let source = trace_adapt(
            &build_elf64(words, &[], StrtabOrder::GnuLd),
            &[],
            &source_config,
            DecodeMode::Strict,
            &key.bytecode,
            &traced.image,
            key.entry_pc,
        )
        .unwrap();
        let mut device = source.device;
        let shift = (memory.output_start - source_memory.output_start) as usize;
        device.outputs = device.outputs.get(shift..).unwrap_or_default().to_vec();
        device.memory_layout = memory;
        let statement = Statement {
            continuation: None,
            device,
        };
        let layout = Layout::new_with_configuration(
            key.bytecode.log_K(),
            usize::from(source.trace.log_K_ram.max(10)),
            key.bytecode.lowest_address(),
            configuration,
        )
        .unwrap();
        let preprocessing = ProverPreprocessing::<WhirBits>::new(
            Arc::new(key.bytecode),
            traced.image,
            MachineConfig::default(),
            (),
            key.entry_pc,
        )
        .unwrap();
        let witness = BinaryJoltWitness::from_facts(
            layout,
            preprocessing.shared_bytecode().clone(),
            &source.trace.facts,
            preprocessing.image(),
        )
        .unwrap();
        Self {
            preprocessing,
            statement,
            witness,
        }
    }

    /// The honest program keyed by its own text.
    fn honest(words: &[u32]) -> Self {
        Self::new(words, 0, |memory| config_of(memory, 0))
    }

    fn proof(&self) -> Vec<u8> {
        prove(
            &self.preprocessing,
            &self.statement,
            &self.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    }

    fn forged_memory_read(&self) -> Vec<u8> {
        let forged = ForgedBackend::memory_read();
        let parameters = self.preprocessing.registered_parameters().unwrap();
        let _ = prove_admitted_in(
            &self.preprocessing,
            &self.statement,
            &self.witness,
            None,
            &BinaryJoltBackend::optimized(),
            &forged,
            &parameters,
            SourcePreparation::Cpu,
            |_| {},
        )
        .unwrap_err();
        forged.take_proof()
    }

    /// Forges `memory.read` from the genuine witness and asserts semantic rejection.
    fn assert_rejected(&self) {
        let proof = self.forged_memory_read();
        let error = verify(VerifyRequest::bytes(
            self.preprocessing.verifier(),
            &self.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap_err();
        assert_semantic_batch_rejection(&error, "memory.read", "ram protection");
    }
}

fn preprocess(words: &[u32]) -> Program {
    let config = MemoryConfig {
        max_input_size: 64,
        max_output_size: 64,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x2000,
        program_size: None,
    };
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    preprocess_with_configuration(&elf, config, DecodeMode::Strict, Configuration::RV64I).unwrap()
}

/// The layout's configuration with the program region grown by
/// `program_growth` bytes, which moves the canary up.
fn config_of(memory: &MemoryLayout, program_growth: u64) -> MemoryConfig {
    MemoryConfig {
        max_input_size: memory.max_input_size,
        max_output_size: memory.max_output_size,
        max_trusted_advice_size: memory.max_trusted_advice_size,
        max_untrusted_advice_size: memory.max_untrusted_advice_size,
        stack_size: memory.stack_size,
        heap_size: memory.heap_size,
        program_size: Some(memory.program_size + program_growth),
    }
}

/// Stores the doubleword `values` in order to `target`.
fn stores(target: u64, values: &[i32]) -> Vec<u32> {
    let mut words = Vec::new();
    address(&mut words, 6, target);
    for &value in values {
        words.extend([asm::addi(5, 0, value), asm::sd(6, 5, 0)]);
    }
    words.push(asm::jolt_success());
    words
}

/// Code rows from the text end through the doubleword at [`AFTER_TEXT`].
fn pad_through_after_text(words: &[u32]) -> usize {
    Stride::FULL.slots(AFTER_TEXT + 8 - RAM_START_ADDRESS) as usize - words.len()
}

/// The key layout of `stores(_, values)`, whose length fixes it.
fn layout_for(values: &[i32]) -> MemoryLayout {
    MemoryLayout::try_new(&preprocess(&stores(RAM_START_ADDRESS, values)).memory_config).unwrap()
}

// keep: (e) an unadvised proof that changes a code word is rejected
#[test]
fn unadvised_code_word_change_is_rejected() {
    let words = stores(AFTER_TEXT, &[7]);
    let pad = pad_through_after_text(&words);
    Run::new(&words, pad, |memory| config_of(memory, 0)).assert_rejected();
}

// keep: (e) an unadvised proof that changes a canary word is rejected
#[test]
fn unadvised_canary_word_change_is_rejected() {
    let values = [7];
    // The canary starts inside the text's last doubleword; the next one lies wholly inside it.
    let canary = layout_for(&values).stack_end.next_multiple_of(8);
    let words = stores(canary, &values);
    // The tracer's canary sits above the key's, so the store is legal there.
    Run::new(&words, 0, |memory| config_of(memory, 256)).assert_rejected();
}

// keep: (e) an unadvised proof that changes an input word is rejected
#[test]
fn unadvised_input_word_change_is_rejected() {
    // Restoring the word keeps the final-RAM output check satisfied, so only
    // protection rejects.
    let values = [7, 0];
    let input = layout_for(&values).input_start;
    let words = stores(input, &values);
    // The tracer's outputs start at the key's input, so the store is legal there.
    Run::new(&words, 0, |memory| MemoryConfig {
        max_input_size: 0,
        max_output_size: memory.max_input_size + memory.max_output_size,
        ..config_of(memory, 0)
    })
    .assert_rejected();
}

// keep: (e) a code word changed and later restored is rejected, though its final value is initial
#[test]
fn unadvised_change_then_restore_is_rejected() {
    let words = stores(AFTER_TEXT, &[7, 0]);
    let pad = pad_through_after_text(&words);
    Run::new(&words, pad, |memory| config_of(memory, 0)).assert_rejected();
}

// keep: (a) a full-word store of a code word's own value proves and verifies without advice
#[test]
fn unadvised_same_value_code_store_is_accepted() {
    let run = Run::honest(&[
        asm::auipc(6, 0),
        asm::ld(5, 6, 0),
        asm::sd(6, 5, 0),
        asm::jolt_success(),
    ]);
    verify(VerifyRequest::bytes(
        run.preprocessing.verifier(),
        &run.statement,
        &run.proof(),
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let prefix = run.forged_memory_read();
    let error = verify(VerifyRequest::bytes(
        run.preprocessing.verifier(),
        &run.statement,
        &prefix,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap_err();
    assert_honest_prefix_passes_batch(&error, "memory.read", "same-value code store");
}

// keep: (a) a byte store of a code byte's own value proves and verifies without advice
#[test]
fn unadvised_same_value_narrow_store_to_code_is_accepted() {
    let run = Run::honest(&[
        asm::auipc(6, 0),
        asm::lb(5, 6, 1),
        asm::sb(6, 5, 1),
        asm::jolt_success(),
    ]);
    verify(VerifyRequest::bytes(
        run.preprocessing.verifier(),
        &run.statement,
        &run.proof(),
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let prefix = run.forged_memory_read();
    let error = verify(VerifyRequest::bytes(
        run.preprocessing.verifier(),
        &run.statement,
        &prefix,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap_err();
    assert_honest_prefix_passes_batch(&error, "memory.read", "same-value code store");
}

// keep: (d) an unadvised proof draws the RAM protection coefficient exactly once
#[test]
fn unadvised_proof_draws_the_protection_coefficient_once() {
    let run = Run::honest(&[asm::addi(5, 0, 1), asm::jolt_success()]);
    let proof = run.proof();
    assert!(
        inspect(&proof, run.preprocessing.verifier(), &run.statement)
            .unwrap()
            .advice()
            .is_none()
    );
    let transcript: RecordedTranscript = replay_bytes(VerifyRequest::bytes(
        run.preprocessing.verifier(),
        &run.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let draws = transcript
        .draws()
        .iter()
        .filter(|draw| draw.caller.file().ends_with("memory/read/verify.rs"))
        .map(|draw| draw.fields)
        .collect::<Vec<_>>();
    // Three register coefficients and one protection coefficient.
    assert_eq!(draws, [1; 4]);
}
