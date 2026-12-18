//! The RAM port plan, its wire sections and its transcript draws.

use super::{calls, PC, WORDS};
use binary_jolt_arith::{
    Addon, Bytecode, Configuration, Layout, PortBytecode, PortFixture, TraceExponent,
};
use binary_jolt_isa::PortCall;
use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
use binary_jolt_verifier::program::PublicProgram;
use binary_jolt_verifier::stages::memory::read::{RamPortFields, RamPortPlan};
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;

fn port_code(words: &[u32]) -> PortBytecode {
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let (source, _) = calls(fixture, words, PC);
    PortBytecode::preprocess(&source, &layout, fixture).unwrap()
}

/// The plan `CheckedInputs::with_port_plan` builds from the calls in `words`.
fn plan(words: &[u32], exponents: &[(usize, u8)]) -> RamPortPlan {
    let device = JoltDevice::new(&MemoryConfig {
        max_input_size: 0,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 8,
        heap_size: 512,
        program_size: Some(8),
    });
    let configuration = Configuration::RV64I;
    let log_ram = configuration.min_log_ram();
    let layout = Layout::new_with_configuration(
        2,
        log_ram,
        device.memory_layout.get_lowest_address(),
        configuration,
    )
    .unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
    let program = PublicProgram::new(&bytecode, vec![(4, 0x6f)], bytecode.pc_base()).unwrap();
    let row = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let preprocessing = VerifierPreprocessing::<WhirBits>::public(program, (), &admission)
        .with_descriptor(row.digest())
        .unwrap();
    let statement = Statement {
        device,
        continuation: None,
    };
    let log_ram = u8::try_from(log_ram).unwrap();
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::literal::<1>(),
        log_ram,
        RAM_START_ADDRESS,
    )
    .unwrap();
    assert!(checked.port_plan().is_empty());
    checked
        .with_port_plan(&port_code(words), exponents)
        .unwrap()
        .port_plan()
        .clone()
}

fn family(word: u32) -> usize {
    let code = port_code(&[word]);
    let row = code.rows().iter().find(|row| row.call.is_some()).unwrap();
    RamPortPlan::family(PortCall::from_advice_code(u32::try_from(row.imm).unwrap()).unwrap())
}

// keep: (c) an e_P = 0 family is absent from the plan, the sections and the port draws
#[test]
fn empty_port_family_sends_no_target_and_consumes_no_field() {
    let keccak = family(WORDS[0]);
    let bigint = family(WORDS[4]);
    let with_empty = plan(&[WORDS[0], WORDS[4]], &[(keccak, 3), (bigint, 0)]);
    assert!(with_empty.families().iter().map(|f| f.id).eq([keccak]));
    assert_eq!(
        with_empty.fields(true),
        RamPortFields {
            virtual_readers: 1,
            read_writers: 1,
            value_writers: 1,
        }
    );
    let occupied = plan(&[WORDS[0], WORDS[4]], &[(keccak, 3)]);
    assert_eq!(with_empty, occupied);
    assert_eq!(with_empty.fields(true).read(), 2);
}
