use std::collections::HashSet;

use super::{
    asm, build_elf64, memory_config, misaligned_program, trace_program_under, traced_fixture,
    StrtabOrder,
};
use binary_jolt_arith::{
    lanes::LaneLayout, Addon, BitsRow, Bytecode, Configuration, Layout, LoweringInstruction,
    MemoryFamily, Variant,
};
use binary_jolt_isa::{decode_elf_with_mode, DecodeMode, PortCall};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::key::ProgramKeyError;
use binary_jolt_prover::key::{derive_program_key, ProgramSource};
use binary_jolt_prover::prover::{prove, ProverPreprocessing};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_verifier::admission::descriptor::DomainError;
use binary_jolt_verifier::admission::{descriptor::DescriptorDigest, Admission};
use binary_jolt_verifier::claims::bytecode_read::{BytecodeConsumer, FamilyOccupancy};
use binary_jolt_verifier::commitment::Face;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::format::{FormatError, ProofKind, PREFIX_BYTES};
use binary_jolt_verifier::key::KeyError;
use binary_jolt_verifier::key::{FamilyEntry, ProgramKey};
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode, PublicProgram};
use binary_jolt_verifier::public::bytecode::packed_bytecode_columns;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use jolt_field::{One, Zero, F128};

use crate::segment_replay::trace_adapt;

#[test]
fn bigint_profile_without_scope_is_rejected_by_prover_and_verifier() {
    let (words, _, _) = misaligned_program(&[]);
    let keccak = trace_program_under(&words, Configuration::RV64I.with(Addon::Xkeccak));
    let (keccak_preprocessing, keccak_witness) =
        traced_fixture::<TransparentBits>(&keccak, ProgramMode::Public);
    let backend = BinaryJoltBackend::optimized();
    let mut proof = prove(
        &keccak_preprocessing,
        &keccak.statement,
        &keccak_witness,
        &backend,
    )
    .unwrap();
    assert_eq!(
        crate::inspect(&proof, keccak_preprocessing.verifier(), &keccak.statement)
            .unwrap()
            .exponents(),
        [0, 0]
    );
    verify(VerifyRequest::bytes(
        keccak_preprocessing.verifier(),
        &keccak.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();

    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    let bigint = trace_program_under(&words, configuration);
    assert!(bigint
        .bytecode
        .decoded_rows()
        .iter()
        .all(|row| row.call.is_none()));
    let admission = Admission::fixture::<TransparentBits>(configuration, ProgramMode::Public);
    let program =
        PublicProgram::new(&bigint.bytecode, bigint.image.clone(), bigint.entry_pc).unwrap();
    let preprocessing = VerifierPreprocessing::<TransparentBits>::public(program, (), &admission);
    assert!(matches!(
        ProverPreprocessing::<TransparentBits>::new_descriptor(
            bigint.bytecode,
            bigint.image,
            MachineConfig::default(),
            (),
            DescriptorDigest([0; 32]),
            &admission,
            bigint.entry_pc
        ),
        Err(ProgramKeyError::Key(KeyError::Descriptor(
            DomainError::NotAdmitted
        )))
    ));
    let verify_bigint = |bytes: &[u8]| {
        verify(VerifyRequest::bytes(
            &preprocessing,
            &bigint.statement,
            bytes,
            ByteAdmission::Execution,
            Single::default(),
        ))
    };
    assert!(matches!(
        verify_bigint(&proof),
        Err(BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
            FormatError::DisallowedKind(kind)
        ))) if kind == ProofKind::RegisteredNative as u8
    ));
    proof[PREFIX_BYTES - 1] = ProofKind::Bigint as u8;
    assert!(matches!(
        verify_bigint(&proof),
        Err(BinaryJoltVerifierError::Descriptor(
            DomainError::NotAdmitted
        ))
    ));
}

#[test]
fn bigint_elf_agrees_across_source_typed_public_and_committed_bytecode() {
    let setup = [
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
        asm::addi(5, 0, 2),
        asm::sd(10, 5, 0),
    ];
    let calls = [
        (0xc400_000b, 112, MemoryFamily::Bigint, 0),
        (0xc400_100b, 113, MemoryFamily::Bigint, 1),
        (0xc400_200b, 114, MemoryFamily::Bigint, 2),
        (0xc400_300b, 115, MemoryFamily::Bigint, 3),
        (0xc200_000b, 96, MemoryFamily::Keccak, 0),
        (0xc200_100b, 97, MemoryFamily::Keccak, 1),
        (0xc200_200b, 98, MemoryFamily::Keccak, 2),
        (0xc200_300b, 99, MemoryFamily::Keccak, 3),
    ];
    let words = setup
        .into_iter()
        .chain(calls.map(|call| call.0))
        .chain([asm::jolt_success()])
        .collect::<Vec<_>>();
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let configuration = Configuration::RV64I
        .with(Addon::Xbigint)
        .with(Addon::Xkeccak);
    let memory = memory_config();
    let decode = DecodeMode::Strict;
    let program = preprocess_with_configuration(&elf, memory, decode, configuration).unwrap();
    let source = decode_elf_with_mode(&elf, &configuration.source_profile(), decode).unwrap();
    let code = &program.bytecode;
    let layout = Layout::new_with_configuration(
        code.log_K(),
        configuration.min_log_ram(),
        code.lowest_address(),
        configuration,
    )
    .unwrap();
    let typed = source
        .instructions
        .iter()
        .enumerate()
        .map(|(index, instruction)| {
            if let Some(&(_, _, family, flavour)) =
                index.checked_sub(setup.len()).and_then(|i| calls.get(i))
            {
                LoweringInstruction::Call {
                    pc: instruction.row().address as u64,
                    family,
                    flavour,
                }
            } else {
                LoweringInstruction::Source(*instruction)
            }
        })
        .collect::<Vec<_>>();
    let typed_code = Bytecode::preprocess_descriptors(&typed, &layout).unwrap();
    assert_eq!(typed_code.rows(), code.rows());
    let public =
        PublicProgram::lower(&typed, &layout, program.image.clone(), program.entry_pc).unwrap();
    let admission = Admission::fixture::<TransparentBits>(configuration, ProgramMode::Committed);
    let (key, committed) = derive_program_key::<TransparentBits>(
        &(),
        &ProgramSource {
            entry_pc: program.entry_pc,
            instructions: &source.instructions,
            image: &program.image,
            layout: &layout,
        },
        &admission,
    )
    .unwrap();
    assert_eq!(public.program_digest(), key.program_digest());
    assert_eq!(public.metadata(), key.metadata());
    assert_eq!(
        key.metadata()
            .families
            .iter()
            .map(|entry| entry.kind)
            .collect::<Vec<_>>(),
        [2, 6]
    );
    let decoded = ProgramKey::<TransparentBits>::from_bytes_descriptor(
        &(),
        key.descriptor_digest(),
        &key.to_bytes(),
        &admission,
    )
    .unwrap();
    assert_eq!(decoded.digest(), key.digest());
    let bigint_family = FamilyEntry { kind: 6, n_max: 32 };
    assert!(bigint_family.admits(0));
    assert!((1..=u8::MAX).all(|exponent| !bigint_family.admits(exponent)));

    let geometry = key.metadata().geometry;
    let offset = geometry.face_offset(Face::Bytecode);
    let committed_rows = &committed.rows[offset..offset + public.rows().len()];
    assert_eq!(public.rows().as_slice(), committed_rows);

    let mut opcodes = HashSet::new();
    for (i, (_, opcode, family, flavour)) in calls.into_iter().enumerate() {
        let index = setup.len() + i;
        assert_eq!(code.family_opcode(index), Some(opcode));
        assert_eq!(typed_code.family_opcode(index), Some(opcode));
        assert!(opcodes.insert(opcode));
        let call = &code.decoded_rows()[index];
        assert_eq!(
            (call.variant, call.rs1, call.rs2, call.rd),
            (Some(Variant::ADVICE), 10, 11, 12)
        );
        let port = PortCall::from_advice_code(call.imm as u32).unwrap();
        assert_eq!(port.advice_code() % 256, u32::from(flavour));
        assert_eq!(
            matches!(port, PortCall::Bigint(_)),
            family == MemoryFamily::Bigint
        );
        assert_consumers_read_committed_row(code, committed_rows, configuration, index);
    }

    let execution = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        decode,
        code,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    assert!(!execution.device.panic);
    assert_eq!(execution.trace.ports.len(), calls.len());
}

/// Each consumer present under `configuration` with Keccak and bigint calls reads its value of
/// row `index` from the committed bytecode columns folded at that row's Boolean point.
fn assert_consumers_read_committed_row(
    code: &Bytecode,
    committed_rows: &[BitsRow],
    configuration: Configuration,
    index: usize,
) {
    let row = &code.rows()[index];
    let point = (0..code.log_K())
        .map(|bit| {
            if index >> bit & 1 == 0 {
                F128::zero()
            } else {
                F128::one()
            }
        })
        .collect::<Vec<_>>();
    let columns = packed_bytecode_columns(committed_rows, &point, configuration).unwrap();
    let layout = LaneLayout::new(configuration);
    for (_, consumer) in BytecodeConsumer::present(
        configuration,
        FamilyOccupancy {
            bigint: true,
            ..FamilyOccupancy::EMPTY
        },
    ) {
        let expected = consumer.row_value(row);
        for (bit, position) in consumer.lanes(&layout, configuration).enumerate() {
            assert_eq!(
                columns[position],
                F128::from_raw(u128::from((expected >> bit) & 1))
            );
        }
    }
}
