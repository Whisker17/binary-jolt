//! Frozen legacy integer requests cannot select the default protocol.

use super::{
    family::{div, mul},
    support::asm,
};
use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout};
use binary_jolt_isa::decode_instruction;
use binary_jolt_prover::{key::ProgramKeyError, prover::ProverPreprocessing};
use binary_jolt_verifier::admission::{descriptor::DescriptorDigest, Admission};
use binary_jolt_verifier::{
    admission::descriptor::DomainError,
    error::KeyError,
    format::{FormatError, ProofKind},
    program::{MachineConfig, ProgramMode},
    whir::WhirBits,
};
use common::constants::RAM_START_ADDRESS;

fn rv64m(funct3: u32, rd: u8, rs1: u8, rs2: u8) -> u32 {
    0x33 | u32::from(rd) << 7 | funct3 << 12 | u32::from(rs1) << 15 | u32::from(rs2) << 20 | 1 << 25
}

fn honest(rd: u8) -> [u32; 5] {
    [
        rv64m(0b000, rd, 3, 1),
        rv64m(0b011, rd + 1, 2, 3),
        rv64m(0b101, rd + 2, 3, 2),
        rv64m(0b111, rd + 3, 2, 3),
        rv64m(0b110, rd + 4, 1, 0),
    ]
}

#[test]
fn integer_fixture_requests_reject_unknown_descriptors_in_every_program_mode() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let fixtures = [
        vec![mul(5, 3, 3), div(6, 3, 1), mul(7, 3, 2)],
        vec![mul(0, 3, 3), div(0, 3, 3)],
        vec![mul(5, 3, 1)],
        vec![mul(5, 3, 1), div(6, 1, 3), mul(7, 3, 1)],
        (0..9).map(|i| mul(5 + (i % 3) as u8, 3, 1)).collect(),
        honest(5).to_vec(),
        honest(5).repeat(2),
        vec![mul(5, 3, 3)],
    ];
    for middle in fixtures {
        let mut words = vec![
            asm::auipc(2, 0),
            asm::addi(2, 2, -8),
            asm::addi(1, 0, 0),
            asm::addi(3, 0, 3),
        ];
        words.extend(middle);
        words.extend([asm::addi(1, 1, 1), asm::blt(1, 3, -4), asm::jolt_success()]);
        let instructions = words
            .iter()
            .enumerate()
            .map(|(i, &word)| {
                decode_instruction(
                    word,
                    RAM_START_ADDRESS + 4 * i as u64,
                    false,
                    &configuration.source_profile(),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let layout =
            Layout::new_with_configuration(6, 5, RAM_START_ADDRESS - 16, configuration).unwrap();
        let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
        let image = words
            .chunks(2)
            .enumerate()
            .map(|(i, pair)| {
                (
                    4 + i as u64,
                    u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32),
                )
            })
            .collect::<Vec<_>>();
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            assert!(matches!(
                ProverPreprocessing::<WhirBits>::new_descriptor(
                    bytecode.clone(),
                    image.clone(),
                    MachineConfig {
                        program: mode,
                        ..MachineConfig::default()
                    },
                    (),
                    DescriptorDigest([0; 32]),
                    &Admission::fixture::<WhirBits>(configuration, mode),
                    RAM_START_ADDRESS
                ),
                Err(ProgramKeyError::Key(KeyError::Descriptor(
                    DomainError::NotAdmitted
                )))
            ));
        }
    }
}

#[test]
fn frozen_legacy_integer_prefixes_retire_before_geometry() {
    let prefixes: &[&[u8]] = &[
        &[4, 5, 0, 0],
        &[4, 5, 1, 1],
        &[4, 5, 2, 2],
        &[4, 5, 5, 5],
        &[4, 255, 255, 255],
        &[5, 255, 255, 255],
    ];
    for prefix in prefixes {
        for suffix in [&[][..], &[0][..], &[1][..], &[0; 16][..]] {
            let bytes = [*prefix, suffix].concat();
            assert_eq!(
                ProofKind::Integer.read(&bytes).unwrap_err(),
                FormatError::WrongMagic
            );
        }
    }
}
