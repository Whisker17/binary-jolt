//! The panicking counting loop with enough heap for a three-chunk RAM index.

use binary_jolt_arith::Configuration;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use common::jolt_device::{MemoryConfig, MemoryLayout};

use crate::runs::support::{self, Program};

pub const LOG_T: u8 = 6;

/// Builds the public panicking loop at the maximum RAM exponent of its 8 KiB heap layout.
/// The heap plus the I/O, program and canary rounds to 16 KiB, or 2^11 words.
/// `crates/binary-jolt-arith/src/layout.rs::chunk_counts` minimizes total chunk count
/// subject to a five-bit limit per chunk and the sheet capacity. The three-bit
/// bytecode index has one chunk and the eleven-bit RAM index splits into [4, 4, 3].
/// The RAM product has degree four by
/// `crates/binary-jolt-verifier/src/claims/ram/ra_product.rs::RamRaProductSymbolic::degree`.
/// For this fixed program and ISA, the work is O(2^t + 2^a) for trace exponent t and RAM
/// exponent a. The base fixture interprets the trace, then the prover replays it once
/// per RAM size.
pub fn fixture() -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
) {
    let (mut statement, preprocessing, base, facts) = support::program_facts_under(
        Program::CountingLoopPanics,
        LOG_T,
        ProgramMode::Public,
        Configuration::RV64I,
    );
    let memory = &statement.device.memory_layout;
    let expanded = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: memory.max_input_size,
        max_output_size: memory.max_output_size,
        max_trusted_advice_size: memory.max_trusted_advice_size,
        max_untrusted_advice_size: memory.max_untrusted_advice_size,
        stack_size: memory.stack_size,
        heap_size: 8 * 1024,
        program_size: Some(memory.program_size),
    })
    .expect("the wide RAM memory layout");
    assert_eq!(expanded.get_lowest_address(), memory.get_lowest_address());
    let ram_exponent = expanded.max_ram_k().expect("the admitted RAM size").ilog2();
    assert_eq!(ram_exponent, 11);
    statement.device.memory_layout = expanded;
    assert!(statement.device.panic);

    // The guest never accesses the added heap, so replay the interpreted facts with
    // the same bytecode and initial RAM words under the wider committed layout.
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        base.trace_exponent().expect("the trace exponent"),
        u8::try_from(ram_exponent).expect("RAM exponent fits in the header"),
        base.final_pc(),
    )
    .expect("the wide RAM statement admits");
    let layout = checked.layout();
    assert_eq!(layout.bytecode_ra().len(), 1);
    assert_eq!(layout.ram_ra().len(), 3);
    let witness = BinaryJoltWitness::from_facts(
        layout.clone(),
        preprocessing.shared_bytecode().clone(),
        &facts,
        preprocessing.initial_ram(&checked),
    )
    .expect("the panicking trace replays in wide RAM");
    (statement, preprocessing, witness)
}
