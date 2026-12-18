use super::super::address;
use super::{asm, trace_program, MemoryConfig, MemoryLayout, RegistrationDescriptor, Traced};
use binary_jolt_prover::prover::wire_log;
use binary_jolt_prover::{backend::BinaryJoltBackend, continuation::ChunkBuilder};
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::{
    admission::descriptor::rows,
    continuation::Role,
    proof::{
        inspect,
        stream::{ProofReads, ReadSection},
    },
    verifier::{verify, Chunk, VerifyRequest},
};

pub(super) fn delayed_read(
    row: &RegistrationDescriptor,
    bytes: &[u8],
    trace_bits: u8,
    delayed_chunks: usize,
) -> Traced {
    let config = MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: (bytes.len() as u64).next_power_of_two().max(8),
        max_output_size: 32,
        stack_size: 256,
        heap_size: 0x1000,
        program_size: None,
    };
    let memory = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0x1000),
        ..config
    })
    .unwrap();
    let high_word = (bytes.len() - 1) / 8;
    let mut words = vec![asm::auipc(20, 0), asm::addi(6, 0, 3), 0x0263_03b3]; // mul x7,x6,x6
    words.resize(
        (delayed_chunks << trace_bits).max(words.len()),
        asm::addi(0, 0, 0),
    );
    address(
        &mut words,
        20,
        memory.untrusted_advice_start + 8 * high_word as u64,
    );
    words.push(asm::ld(8, 20, 0));
    address(&mut words, 20, memory.output_start);
    words.push(asm::sd(20, 8, 0));
    words.push(asm::jolt_success());
    let mut traced = trace_program(row, config, &words, bytes, trace_bits, true);
    let mut expected = [0; 8];
    let tail = &bytes[high_word * 8..];
    expected[..tail.len()].copy_from_slice(tail);
    assert_eq!(traced.statement.device.outputs, expected);
    let stall = *traced.execution.facts.last().unwrap();
    let last_instruction = traced
        .execution
        .facts
        .iter()
        .position(|fact| *fact == stall)
        .unwrap();
    traced.execution.facts.truncate(last_instruction + 1);
    traced
}

// keep: (c) the first chunk opens genesis before sealing the RAM snapshot
#[test]
fn first_opens_the_exact_genesis_source_before_sealing_its_outgoing_ram() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    for bytes in [vec![0x37], {
        let mut partial = vec![0; 267];
        partial[264..].copy_from_slice(&[0x51, 0x62, 0x73]);
        partial
    }] {
        let traced = delayed_read(&row, &bytes, 6, 1);
        let preprocessing = &traced.preprocessing;
        let backend = BinaryJoltBackend::optimized();
        let parameters = Default::default();
        let (mut builder, mut sealer) = ChunkBuilder::new(
            preprocessing,
            &traced.statement,
            traced.log_t,
            None,
            &parameters,
        )
        .unwrap()
        .with_untrusted_advice(&bytes, 3)
        .unwrap()
        .into_prover(&backend)
        .with_validated_trace(&traced.execution.facts)
        .unwrap()
        .into_parts();
        let first = traced
            .execution
            .facts
            .iter()
            .find_map(|&fact| builder.push(fact).unwrap())
            .unwrap();
        assert_eq!(
            first.statement.continuation.as_ref().unwrap().role(),
            Role::First
        );
        let memory = &traced.statement.device.memory_layout;
        let high = memory
            .remapped_word_address(memory.untrusted_advice_start)
            .unwrap() as usize
            + (bytes.len() - 1) / 8;
        let expected = u64::from_le_bytes(
            traced
                .statement
                .device
                .outputs
                .as_slice()
                .try_into()
                .unwrap(),
        );
        assert_ne!(expected, 0);
        assert_eq!(first.witness.final_ram()[high], expected);
        assert!(first.snapshot_out.is_some());
        let (proved, logs) = wire_log::capture(|| sealer.prove(first).unwrap());
        assert!(proved.certificate.is_none());
        let statement = &proved.chunk.statement;
        let common = sealer.advised_execution().unwrap();
        let verifier = preprocessing.verifier();
        let mut proof = proved.chunk.proof;
        let receipt = verify(VerifyRequest::chunk_bytes(
            verifier,
            statement,
            &proof,
            Chunk(Some(common)),
        ))
        .unwrap();
        assert!(receipt.seal().is_some());
        assert!(receipt.request_out().is_some());
        assert!(receipt.request_in().is_none());
        let reads = ProofReads::capture(|| {
            let replay = verify(VerifyRequest::chunk_bytes(
                verifier,
                statement,
                &proof,
                Chunk(Some(common)),
            ))?;
            assert_eq!(receipt.seal(), replay.seal());
            Ok(())
        })
        .unwrap();
        let header = inspect(&proof, verifier, statement).unwrap();
        let honest = header.advice().unwrap();
        assert_eq!(honest.n_max, 3);
        assert_eq!(honest.digest, common.digest());
        let at = |site| {
            logs[0]
                .iter()
                .find(|item| item.label == site)
                .unwrap()
                .range
                .start
        };
        let start = reads.section_start(ReadSection::AdviceOpening).unwrap();
        let closing = reads
            .round_offsets()
            .filter(|&offset| offset >= start)
            .last()
            .unwrap();
        for offset in [at("advice.evaluation"), at("advice.columns"), closing] {
            proof[offset] ^= 1;
            assert!(verify(VerifyRequest::chunk_bytes(
                verifier,
                statement,
                &proof,
                Chunk(Some(common))
            ))
            .is_err());
            proof[offset] ^= 1;
        }
    }
}

// keep: (e) genesis binds both the replay and the source commitment
#[test]
fn first_rejects_foreign_replay_and_an_independently_committed_source() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let mut alternate = [0x32; 17];
    let bytes = alternate;
    alternate[0] ^= 1;
    let traced = delayed_read(&row, &bytes, 6, 1);
    let backend = BinaryJoltBackend::optimized();
    let parameters = Default::default();
    let first = |bytes: &[u8]| {
        let (mut builder, sealer) = ChunkBuilder::new(
            &traced.preprocessing,
            &traced.statement,
            traced.log_t,
            None,
            &parameters,
        )
        .unwrap()
        .with_untrusted_advice(bytes, 3)
        .unwrap()
        .into_prover(&backend)
        .with_validated_trace(&traced.execution.facts)
        .unwrap()
        .into_parts();
        let witness = traced
            .execution
            .facts
            .iter()
            .find_map(|&fact| builder.push(fact).unwrap())
            .unwrap();
        (witness, sealer)
    };
    let (witness, honest) = first(&bytes);
    let (_, mut foreign) = first(&alternate);
    assert!(foreign.prove(witness).is_err());
    let (other, mut foreign) = first(&alternate);
    let proof = foreign.prove(other).unwrap().chunk;
    let common = honest.advised_execution().unwrap();
    assert_ne!(
        common.identity(),
        foreign.advised_execution().unwrap().identity()
    );
    assert!(verify(VerifyRequest::chunk_bytes(
        traced.preprocessing.verifier(),
        &proof.statement,
        &proof.proof,
        Chunk(Some(common))
    ))
    .is_err());
}
