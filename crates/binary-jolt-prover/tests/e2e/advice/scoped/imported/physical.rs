use super::super::super::{address, asm};
use super::super::package::check_complete_run;
use super::super::{MemoryConfig, MemoryLayout, RegistrationDescriptor, Traced};
use super::{check_run, prove_run, Run};
use binary_jolt_arith::{integer::MOpcode, KeccakCall, TraceExponent};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    continuation::ChunkingError, error::BinaryJoltProverError, prover::ProverPreprocessing,
};
use binary_jolt_trace::adapt_with_keccak_records;
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::join::ChunkProof;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission},
    proof::{admit_integer_chunk, inspect, inspect_checked},
    statement::Statement,
    whir::WhirBits,
};
use common::constants::RAM_START_ADDRESS;
use jolt_program::execution::{JoltProgram, TraceInputs};
use jolt_prover::ProverError;
use jolt_sumcheck::SumcheckError;
use jolt_verifier::VerifierError;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[derive(Clone, Copy)]
enum Write {
    Store {
        value: u16,
        restore: bool,
        split: bool,
    },
    Keccak,
}

fn fixture(row: &RegistrationDescriptor, write: Write, bytes: &[u8], unchecked: bool) -> Traced {
    let log_t = if matches!(write, Write::Keccak) {
        12
    } else {
        6
    };
    let delayed = if matches!(write, Write::Keccak) { 1 } else { 2 };
    let config = MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 256,
        max_output_size: 256,
        stack_size: 256,
        heap_size: 0x20000,
        program_size: Some(0x10000),
    };
    let memory = MemoryLayout::try_new(&config).unwrap();
    let mut words = vec![asm::addi(6, 0, 3), 0x0263_03b3]; // mul x7,x6,x6
    words.resize(delayed << log_t, asm::addi(0, 0, 0));
    match write {
        Write::Store {
            value,
            restore,
            split,
        } => {
            address(
                &mut words,
                5,
                memory.untrusted_advice_start + if split { 7 } else { 128 },
            );
            words.extend([asm::addi(7, 0, i32::from(value)), asm::sd(5, 7, 0)]);
            if restore {
                words.push(asm::sd(5, 0, 0));
            }
        }
        Write::Keccak => {
            address(&mut words, 12, memory.untrusted_advice_start + 128);
            address(&mut words, 10, RAM_START_ADDRESS + 0x11000);
            address(&mut words, 11, RAM_START_ADDRESS + 0x11200);
            words.push(KeccakCall::Sha3_256_64.word());
        }
    }
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        config,
        DecodeMode::Strict,
        (),
        true,
        row.fields().configuration,
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        preprocessing.bytecode().configuration(),
        row.fields().configuration
    );
    let memory_config = admitted.memory_config();
    let entry_pc = admitted.image().entry_address;
    let profile = preprocessing.bytecode().configuration().source_profile();
    let backend = SourceTracerBackend::for_bytecode(preprocessing.bytecode(), DecodeMode::Strict);
    let protected = backend
        .clone()
        .with_protected_words(admitted.protected_words().clone());
    let inputs = || TraceInputs::new(Vec::new(), bytes.to_vec(), Vec::new(), memory_config);
    let guest = JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa());
    let mut source = if unchecked {
        assert!(protected.trace_keccak(&guest, inputs()).is_err());
        let config = MemoryConfig {
            max_untrusted_advice_size: 0,
            max_output_size: memory.max_untrusted_advice_size + memory.max_output_size,
            ..memory_config
        };
        let merged = MemoryLayout::try_new(&config).unwrap();
        assert_eq!(merged.get_lowest_address(), memory.get_lowest_address());
        assert_eq!(merged.output_start, memory.untrusted_advice_start);
        assert!(bytes.iter().all(|&byte| byte == 0));
        let mut source = backend
            .trace_keccak(
                &guest,
                TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), config),
            )
            .unwrap();
        source.device.outputs = source
            .device
            .outputs
            .get(memory.max_untrusted_advice_size as usize..)
            .unwrap_or_default()
            .to_vec();
        source.device.memory_layout = memory.clone();
        source
    } else {
        protected.trace_keccak(&guest, inputs()).unwrap()
    };
    if matches!(write, Write::Keccak) {
        assert_eq!(source.trace.ports.len(), 1);
    }
    if matches!(write, Write::Store { split: true, .. }) {
        assert_eq!(source.trace.second_words.len(), 1);
    }
    source.device.untrusted_advice.clear();
    let mut execution = adapt_with_keccak_records(
        preprocessing.bytecode(),
        &preprocessing.image(),
        &memory,
        entry_pc,
        source.trace,
    )
    .unwrap();
    let stall = *execution.facts.last().unwrap();
    let final_instruction = execution
        .facts
        .iter()
        .position(|fact| *fact == stall)
        .unwrap();
    execution.facts.truncate(final_instruction + 1);
    Traced {
        log_t: TraceExponent::try_from(u64::from(log_t as u8)).unwrap(),
        preprocessing,
        statement: Statement {
            continuation: None,
            device: source.device,
        },
        execution,
    }
}

fn protection_failure(result: Result<Run, ChunkingError>, port_writer: bool) {
    assert!(
        matches!(&result,
            Err(ChunkingError::Prover(BinaryJoltProverError::Batch {batch:"memory.read", source}))
            if match (port_writer, source.as_ref()) {
                (true, BinaryJoltProverError::Prover(ProverError::Sumcheck(
                    SumcheckError::RoundCheckFailed { round: 0, .. }
                ))) => true,
                (false, BinaryJoltProverError::Prover(ProverError::Verifier(
                    VerifierError::StageClaimSumcheckFailed {stage,reason}
                ))) => stage=="memory.read" && reason.contains("disagrees with the expected output fold"),
                _ => false,
            }
        ),
        "{:?}",
        result.err()
    );
}

// keep: (e) protected words stay bound across chunk and store boundaries
#[test]
fn late_equal_stores_and_both_split_words_obey_the_inherited_protection_mask() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    for split in [false, true] {
        let write = Write::Store {
            value: 0,
            restore: false,
            split,
        };
        let traced = fixture(&row, write, &[0; 8], false);
        let run = prove_run(&traced, &[0; 8], 4).unwrap();
        assert_eq!(run.chunks.len(), 3);
        check_run(&traced, &run);
    }
    for (value, restore, split) in [
        (1, false, false),
        (1, true, false),
        (1, false, true),
        (256, false, true),
    ] {
        let traced = fixture(
            &row,
            Write::Store {
                value,
                restore,
                split,
            },
            &[0; 8],
            true,
        );
        protection_failure(prove_run(&traced, &[0; 8], 4), split);
    }
}

fn keccak_advice() -> Vec<u8> {
    // Published SHA3-256 of a 64-byte zero message, in little-endian lanes.
    let digest = [
        0x7e55_cc6f_aba1_0f07_u64,
        0x6967_191f_9442_4dd1,
        0x8d2a_04b9_1e55_4830,
        0xe081_5ed7_fb7a_050a,
    ];
    let mut bytes = vec![0; 128];
    bytes.extend(digest.iter().flat_map(|word| word.to_le_bytes()));
    bytes
}

pub(super) fn late_keccak_fixture() -> (Traced, Vec<u8>) {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let bytes = keccak_advice();
    let traced = fixture(&row, Write::Keccak, &bytes, false);
    (traced, bytes)
}

// keep: (e) a later Keccak call cannot alter unused advice
#[test]
fn late_keccak_preserves_initialized_advice_and_rejects_a_changed_unused_suffix() {
    let (traced, bytes) = late_keccak_fixture();
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let run = prove_run(&traced, &bytes, 4).unwrap();
    assert_eq!(run.chunks.len(), 2);
    for (index, chunk) in run.chunks.iter().enumerate() {
        let checked =
            inspect_checked(&chunk.proof, &traced.preprocessing, &chunk.statement).unwrap();
        assert_eq!(checked.families().keccak_ports().is_empty(), index == 0);
    }
    check_run(&traced, &run);
    check_complete_run(&traced, &run);
    let forged = fixture(&row, Write::Keccak, &[0; 8], true);
    protection_failure(prove_run(&forged, &[0; 8], 4), true);
}

// keep: (b) the final Keccak chunk exports its admitted geometry with zero M records
#[test]
fn final_chunk_keccak_with_zero_m_exports_the_admitted_pinned_geometry() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let bytes = keccak_advice();
    let traced = fixture(&row, Write::Keccak, &bytes, false);
    let run = prove_run(&traced, &bytes, 4).unwrap();
    let [first, final_chunk] = <&[_; 2]>::try_from(run.chunks.as_slice()).unwrap();
    let verifier = traced.preprocessing.verifier();
    let m_counts = |chunk: &ChunkProof| {
        inspect(&chunk.proof, verifier, &chunk.statement)
            .unwrap()
            .counts()
            .unwrap()
            .integer_counts
    };
    assert_eq!(
        m_counts(first),
        MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL))
    );
    assert_eq!(m_counts(final_chunk), [0; MOpcode::ALL.len()]);
    let decoded = admit_integer_chunk(
        &final_chunk.proof,
        verifier,
        &final_chunk.statement,
        Some(&run.common),
        None,
    )
    .unwrap();
    assert_ne!(decoded.checked().families().keccak_ports().len(), 0);
    // Export checks that materializing the pinned geometry reproduces the admitted descriptor.
    let exported = decoded.pinned_continuation_geometry_source();
    assert!(
        exported.as_ref().is_ok_and(Option::is_some),
        "final Keccak chunk must export its admitted geometry: {exported:?}"
    );
}
