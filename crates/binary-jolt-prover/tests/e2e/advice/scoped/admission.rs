use super::{MemoryConfig, ProverPreprocessing, WhirBits};
use binary_jolt_arith::{Configuration, Layout};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::key::{derive_program_key, ProgramKeyError, ProgramSource};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DomainError, RegistrationDescriptor},
        Admission,
    },
    key::{KeyError, ProgramKey},
    program::{MachineConfig, ProgramMode},
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryLayout};
use std::sync::Arc;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

// keep: (e) raw key derivation and preprocessing must not bypass advised ELF admission
#[test]
fn scoped_key_requires_the_admitted_elf_source_and_image() {
    check_scoped_key(
        rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap(),
        true,
    );
    check_scoped_key(rows::node().unwrap(), false);
}

fn check_scoped_key(row: RegistrationDescriptor, continuations: bool) {
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let elf = build_elf64(&[0x13, 0x6f], &[], StrtabOrder::GnuLd);
    let config = MemoryConfig::default();
    let configuration = row.fields().configuration;
    let program =
        preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
    let machine = MachineConfig {
        program: ProgramMode::Committed,
        ..MachineConfig::default()
    };
    assert!(matches!(
        ProverPreprocessing::<WhirBits>::new_descriptor(
            program.bytecode,
            program.image,
            machine,
            (),
            row.digest(),
            &admission,
            program.entry_pc,
        ),
        Err(ProgramKeyError::Key(KeyError::Descriptor(
            DomainError::Context("advised ELF admission required")
        )))
    ));
    let (preprocessing, admitted_elf) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        config,
        DecodeMode::Strict,
        (),
        continuations,
        configuration,
        &admission,
    )
    .unwrap();
    assert_eq!(
        preprocessing
            .admission()
            .advice_row(configuration, continuations),
        Some(&row)
    );
    assert_eq!(
        preprocessing
            .admission()
            .continuation_advice_row(configuration),
        continuations.then_some(&row)
    );
    let bytes = preprocessing.key().unwrap().to_bytes();
    let key = || {
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), &bytes, &admission)
            .unwrap()
    };
    assert!(matches!(
        ProverPreprocessing::from_descriptor_key(
            Arc::clone(preprocessing.shared_bytecode().bytecode()),
            preprocessing.image(),
            (),
            key(),
            &admission,
            admitted_elf.image().entry_address,
        ),
        Err(ProgramKeyError::Key(KeyError::Descriptor(
            DomainError::Context("advised ELF admission required")
        )))
    ));
    let (cached, _) = ProverPreprocessing::from_advice_key(
        &elf,
        config,
        DecodeMode::Strict,
        (),
        key(),
        &admission,
    )
    .unwrap();
    assert_eq!(cached.key().unwrap().to_bytes(), bytes);

    let code = preprocessing.bytecode();
    let source = ProgramSource {
        entry_pc: admitted_elf.image().entry_address,
        instructions: &admitted_elf.image().instructions,
        image: &preprocessing.image(),
        layout: &Layout::new_with_configuration(
            code.log_K(),
            configuration.min_log_ram(),
            code.lowest_address(),
            configuration,
        )
        .unwrap(),
    };
    assert!(matches!(
        derive_program_key::<WhirBits>(&(), &source, &admission),
        Err(ProgramKeyError::Key(KeyError::Descriptor(
            DomainError::Context("advised ELF admission required")
        )))
    ));
}

// keep: (c) the registered profile admits the outermost M instruction
#[test]
fn scoped_key_decodes_outermost_m_instruction_under_its_own_profile() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    // MUL x7,x6,x6 is the first source slot, followed by three data holes.
    let elf = build_elf64(&[0x0263_03b3, 0, 0, 0, 0x6f], &[], StrtabOrder::GnuLd);
    let config = MemoryConfig::default();
    let narrow =
        preprocess_with_configuration(&elf, config, DecodeMode::DataHoles, Configuration::RV64I)
            .unwrap();
    assert_eq!(narrow.bytecode.pc_base(), RAM_START_ADDRESS + 16);
    assert_eq!(narrow.bytecode.extent(), 1);
    assert_eq!(narrow.bytecode.index_of_pc(RAM_START_ADDRESS), None);

    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        config,
        DecodeMode::DataHoles,
        (),
        true,
        row.fields().configuration,
        &admission,
    )
    .unwrap();
    let bytecode = preprocessing.bytecode();
    assert_eq!(bytecode.configuration(), row.fields().configuration);
    assert_eq!(bytecode.pc_base(), RAM_START_ADDRESS);
    assert_eq!(bytecode.extent(), 5);
    assert_eq!(bytecode.index_of_pc(RAM_START_ADDRESS), Some(0));
    assert_eq!(bytecode.family_opcode(0), Some(64));
    let memory = MemoryLayout::try_new(&admitted.memory_config()).unwrap();
    for address in [
        RAM_START_ADDRESS,
        RAM_START_ADDRESS + 8,
        RAM_START_ADDRESS + 16,
    ] {
        let word = memory.remapped_word_address(address).unwrap();
        assert!(admitted.protected_words().contains(word));
    }
}
