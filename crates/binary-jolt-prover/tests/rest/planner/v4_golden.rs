#![cfg(feature = "test-utils")]
#![expect(clippy::unwrap_used, reason = "generated proofs must prove and verify")]

#[expect(dead_code, reason = "shared assembler covers the full instruction set")]
#[path = "../../../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[expect(
    dead_code,
    reason = "shared binary fixture exposes other test entry points"
)]
#[path = "../../support/binary_multiply.rs"]
mod fixture;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::{
    backend::BinaryJoltBackend, commitment::transparent::TransparentBits, prover::prove,
};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind},
    program::ProgramMode,
    verifier::{verify, VerifyRequest},
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[test]
fn native_family_roundtrips_and_rejects_unframed_integer_proofs() {
    let i = Configuration::RV64I;
    let mixed = i.with(Addon::M).with(Addon::Zbc).with(Addon::Xgf128);
    let cases = [
        ("rv64im", i.with(Addon::M), false),
        ("rv64im_zero_records", i.with(Addon::M), true),
        ("carryless", i.with(Addon::Zbc), false),
        ("f128", i.with(Addon::Xgf128), false),
        ("mixed", mixed, false),
        ("mixed_zicclsm", mixed.with(Addon::Zicclsm), false),
    ];
    for (name, configuration, empty) in cases {
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let source_configuration = if empty { i } else { configuration };
            let elf = build_elf64(
                &fixture::guest_words(source_configuration),
                &[],
                StrtabOrder::GnuLd,
            );
            let prepared = fixture::prepare_elf(&elf, configuration, mode, &[]);
            let decode = |bytes: &[u8]| {
                verify(VerifyRequest::bytes(
                    prepared.preprocessing.verifier(),
                    &prepared.statement,
                    bytes,
                    ByteAdmission::Execution,
                    Single::default(),
                ))
            };
            if configuration.m() {
                assert!(
                    matches!(
                        decode(&[4, 1, 1, 1]),
                        Err(BinaryJoltVerifierError::ProofDecode(
                            ProofDecodeError::Format(FormatError::WrongMagic)
                        ))
                    ),
                    "retired integer protocol {name} {mode:?}"
                );
                continue;
            }
            let (bytes, _) = super::programs::check_stream(
                prepared.preprocessing.verifier(),
                &prepared.statement,
                || {
                    prove::<TransparentBits>(
                        &prepared.preprocessing,
                        &prepared.statement,
                        &prepared.witness,
                        &BinaryJoltBackend::optimized(),
                    )
                    .unwrap()
                },
            );
            assert!(
                ProofKind::RegisteredNative.read(&bytes).is_ok(),
                "{name} {mode:?}"
            );
        }
    }
}
