use super::super::super::address;
use super::super::{asm, trace_program, MemoryConfig, MemoryLayout};
use crate::forged::{assert_semantic_batch_rejection, ForgedBackend, ForgedStage};
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_prover::{backend::BinaryJoltBackend, continuation::ChunkBuilder};
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::{
    admission::descriptor::rows,
    continuation::{Continuation, Role},
    verifier::{verify, Chunk, VerifyRequest},
};

// keep: (e) the next chunk cannot omit an authenticated update
#[test]
fn imported_middle_rejects_a_history_omitting_an_authenticated_store_update() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let bytes = [0x37; 8];
    let config = MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        max_output_size: 8,
        stack_size: 256,
        heap_size: 0x1000,
        program_size: None,
    };
    let memory = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0x1000),
        ..config
    })
    .unwrap();
    let mut words = vec![asm::addi(6, 0, 3), 0x0263_03b3]; // mul x7,x6,x6
    words.resize(64, asm::addi(0, 0, 0));
    address(&mut words, 20, memory.untrusted_advice_start);
    words.push(asm::ld(8, 20, 0));
    address(&mut words, 20, memory.output_start);
    words.push(asm::sd(20, 8, 0));
    // Row 128 opens the last chunk, so rows 64..128 form a middle chunk.
    words.resize(129, asm::addi(0, 0, 0));
    words.push(asm::jolt_success());
    let traced = trace_program(&row, config, &words, &bytes, 6, true);
    let facts = &traced.execution.facts[..traced.execution.source_rows];
    let output = traced
        .statement
        .device
        .memory_layout
        .remapped_word_address(memory.output_start)
        .unwrap() as usize;
    let stores = facts
        .iter()
        .enumerate()
        .filter(|(_, fact)| {
            fact.ram_word_index == output as u64 && fact.ram_pre_value != fact.ram_post_value
        })
        .collect::<Vec<_>>();
    assert_eq!(stores.len(), 1);
    let (store_cycle, store) = stores[0];
    assert!((64..128).contains(&store_cycle));
    assert_eq!(store.ram_pre_value, 0);
    assert_eq!(store.ram_post_value, u64::from_le_bytes(bytes));

    let backend = BinaryJoltBackend::optimized();
    let parameters = Default::default();
    let forged = ForgedBackend::disarmed(ForgedStage::MemoryValue);
    let (mut builder, mut sealer) = ChunkBuilder::new(
        &traced.preprocessing,
        &traced.statement,
        traced.log_t,
        None,
        &parameters,
    )
    .unwrap()
    .with_untrusted_advice(&bytes, 3)
    .unwrap()
    .into_prover_with_backend(&backend, &forged)
    .unwrap()
    .with_validated_trace(facts)
    .unwrap()
    .into_parts();
    let mut chunks = facts.iter().filter_map(|&fact| builder.push(fact).unwrap());
    let first = chunks.next().unwrap();
    assert_eq!(
        first.statement.continuation.as_ref().unwrap().role(),
        Role::First
    );
    let first = sealer.prove(first).unwrap();
    assert!(first.certificate.is_none());
    let common = sealer.advised_execution().unwrap().clone();
    let mut middle = chunks.next().unwrap();
    assert_eq!(
        middle.statement.continuation.as_ref().unwrap().role(),
        Role::Middle
    );
    assert_eq!(middle.witness.final_ram()[output], store.ram_post_value);

    // Keep the authenticated trace store and replace only its RAM endpoint.
    // The forged outgoing snapshot commits to that omitted update as well.
    let mut omitted = middle.witness.final_ram().to_vec();
    omitted[output] = store.ram_pre_value;
    middle.witness.replace_final_ram_for_test(omitted);
    let snapshot = Snapshot::commit(middle.witness.final_ram()).unwrap();
    if let Some(Continuation::Middle { snapshot_out, .. }) = &mut middle.statement.continuation {
        *snapshot_out = snapshot.identity();
    }
    middle.snapshot_out = Some(snapshot);
    let statement = middle.statement.clone();
    forged.arm();
    assert!(sealer.prove(middle).is_err());
    let proof = forged.take_proof();
    let error = verify(VerifyRequest::chunk_bytes(
        traced.preprocessing.verifier(),
        &statement,
        &proof,
        Chunk(Some(&common)),
    ))
    .err()
    .unwrap();
    assert_semantic_batch_rejection(&error, "memory.value", "omitted authenticated store");
}
