//! Integer edge fixtures use default BitZ; legacy registration requests remain pending.

#![expect(
    clippy::unwrap_used,
    reason = "fixture construction, proof generation and verification must succeed"
)]

#[expect(
    dead_code,
    reason = "the shared assembler fixture also serves the integration corpus"
)]
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/binary_multiply.rs"
    ));
}

use super::prove;
use crate::backend::BinaryJoltBackend;
use crate::witness_fixtures::asm;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::bitz::plan::{PrimeSource, MAX_PRIME_PHASE_BLOCKS};
use binary_jolt_verifier::format::ProofKind;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::test_utils::transcript_inventory::{
    DuplexEventInventory, MixedPhaseInventory,
};
use binary_jolt_verifier::transcript::RecordedTranscript;
use binary_jolt_verifier::verifier::{replay_bytes, verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use binary_jolt_verifier::{advice::AdvicePolicy, proof::admit_integer};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn assert_phase_block_bound(
    fixture: &str,
    mode: ProgramMode,
    label: &str,
    inventory: &DuplexEventInventory,
    offset: usize,
) {
    assert!(
        inventory.phases.iter().all(|phase| {
            // Growth draws 256 column weights and the batching coefficient together.
            phase.squeeze_bytes <= 4096
                || (label == "non-prime"
                    && phase.field_draws == 257
                    && phase.raw_squeeze_bytes == 0)
        }),
        "{fixture} {mode:?}: {label} phase {} used {} blocks",
        offset
            + inventory
                .phases
                .iter()
                .enumerate()
                .max_by_key(|(_, phase)| phase.squeeze_bytes)
                .unwrap()
                .0,
        inventory.max_phase_blocks
    );
}

#[expect(
    clippy::print_stdout,
    reason = "nextest captures the per-fixture phase maxima"
)]
fn check_squeeze_phases(
    recorded: &RecordedTranscript,
    checked: &CheckedInputs<'_, WhirBits>,
    proof: &[u8],
    mode: ProgramMode,
) {
    let thread = std::thread::current();
    let fixture = thread.name().unwrap();
    let MixedPhaseInventory {
        recorded: inventory,
        before_prime: before,
        prime: search,
        fq_outer,
        fq_inner,
        after_prime: after,
        prime_source,
        ..
    } = MixedPhaseInventory::from_recorded(recorded, checked, proof).unwrap();
    if prime_source.is_some() {
        for (label, inventory) in [
            ("Fq IntegerOuter", &fq_outer),
            ("Fq IntegerInner", &fq_inner),
        ] {
            assert_phase_block_bound(fixture, mode, label, inventory, 0);
            println!(
                "phase maxima {fixture} {mode:?}: {label} {} bytes / {} blocks ({} phases)",
                inventory.max_phase_bytes,
                inventory.max_phase_blocks,
                inventory.phases.len()
            );
        }
    } else {
        println!("phase maxima {fixture} {mode:?}: Fq absent");
    }
    assert!(inventory.absorb_bytes <= 1 << 25);
    assert!(inventory.phases.len() <= 2048);
    assert_eq!(
        inventory.phases.len(),
        before.phases.len() + search.phases.len() + after.phases.len()
    );
    assert_eq!(
        search.phases.len(),
        usize::from(matches!(prime_source, Some(PrimeSource::Sampled { .. }))),
        "{fixture} {mode:?}: unexpected number of prime-search phases"
    );
    let max_prime_blocks = MAX_PRIME_PHASE_BLOCKS;
    assert_eq!(max_prime_blocks, 2_474);
    assert!(
        search.max_phase_blocks as u64 <= max_prime_blocks,
        "{fixture} {mode:?}: prime phase used {} blocks, above {max_prime_blocks}",
        search.max_phase_blocks
    );
    for (segment, offset) in [
        (&before, 0),
        (&after, before.phases.len() + search.phases.len()),
    ] {
        assert_phase_block_bound(fixture, mode, "non-prime", segment, offset);
    }
    println!(
        "phase maxima {fixture} {mode:?}: prime {} bytes / {} blocks, non-prime {} bytes / {} blocks",
        search.max_phase_bytes,
        search.max_phase_blocks,
        before.max_phase_bytes.max(after.max_phase_bytes),
        before.max_phase_blocks.max(after.max_phase_blocks)
    );
}

#[derive(Clone, Copy)]
enum DomainRequest {
    Exponents([u8; 2]),
    FullTracePadding,
}

struct Case<'a> {
    words: &'a [u32],
    domains: DomainRequest,
    live: [usize; 2],
    registers: &'a [(usize, u64)],
}

impl Case<'_> {
    fn prove_in_both_modes(&self) {
        let configuration = Configuration::RV64I.with(Addon::M);
        let mut words = vec![
            asm::auipc(20, 0),
            asm::addi(20, 20, -8),
            asm::addi(2, 0, 21),
            asm::addi(3, 0, 3),
        ];
        words.extend_from_slice(self.words);
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let row = rows::fixture(
                configuration,
                if mode == ProgramMode::Public { 1 } else { 2 },
            )
            .unwrap();
            let admission =
                Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
            let prepared = fixture::prepare_elf_with_scheme::<WhirBits>(
                &elf,
                configuration,
                mode,
                &[],
                (),
                &admission,
            );
            for &(register, value) in self.registers {
                assert_eq!(
                    prepared.witness.final_registers().get(register),
                    Some(&value),
                    "{mode:?}, register {register}"
                );
            }
            let records = prepared.witness.integer_records().unwrap();
            let counts = records.counts().map(|count| count as u64);
            assert_eq!(counts[MOpcode::MUL as usize], self.live[0] as u64);
            assert_eq!(counts[MOpcode::DIV as usize], self.live[1] as u64);
            assert_eq!(
                counts.iter().sum::<u64>(),
                self.live.iter().sum::<usize>() as u64
            );
            if let DomainRequest::Exponents(exponents) = self.domains {
                for (count, exponent) in self.live.into_iter().zip(exponents) {
                    assert!(if exponent == 0 {
                        count == 0
                    } else {
                        count <= 1 << (exponent - 1)
                    });
                }
            }
            let proof = prove(
                &prepared.preprocessing,
                &prepared.statement,
                &prepared.witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap();
            let verifier = prepared.preprocessing.verifier();
            let admitted = admit_integer(
                &proof,
                verifier,
                &prepared.statement,
                AdvicePolicy::Forbid,
                None,
            )
            .unwrap();
            let checked = admitted.checked();
            assert_eq!(admitted.header().counts().unwrap().integer_counts, counts);
            assert_eq!(
                checked.prepared_integer().unwrap().plan().is_some(),
                self.live.iter().any(|&count| count != 0)
            );
            if matches!(self.domains, DomainRequest::FullTracePadding) {
                assert!(!checked.families().grows());
            }
            assert!(checked.families().placement().log_rows() <= 32);
            assert!(ProofKind::Integer.read(&proof).is_ok());
            verify(VerifyRequest::bytes(
                verifier,
                &prepared.statement,
                &proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap();
            let recorded = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
                verifier,
                &prepared.statement,
                &proof,
                ByteAdmission::Integer,
                Single::default(),
            ))
            .unwrap();
            check_squeeze_phases(&recorded, checked, &proof, mode);
        }
    }
}

mod registered {
    use super::{Case, DomainRequest};

    #[test]
    fn legacy_t20_registration_rejects_one_direct_record_with_general_absent() {
        Case {
            words: &[0x0231_0533],
            domains: DomainRequest::Exponents([1, 0]),
            live: [1, 0],
            registers: &[(10, 63), (11, 0)],
        }
        .prove_in_both_modes();
    }

    #[test]
    fn legacy_t20_registration_rejects_one_general_record_with_direct_absent() {
        Case {
            words: &[0x0231_45b3],
            domains: DomainRequest::Exponents([0, 1]),
            live: [0, 1],
            registers: &[(10, 0), (11, 7)],
        }
        .prove_in_both_modes();
    }

    #[test]
    fn legacy_t20_registration_rejects_unequal_live_direct_and_general_domains() {
        Case {
            words: &[
                0x0231_0533,
                0x0231_05b3,
                0x0231_0633,
                0x0231_06b3,
                0x0231_4733,
            ],
            domains: DomainRequest::Exponents([3, 1]),
            live: [4, 1],
            registers: &[(10, 63), (11, 63), (12, 63), (13, 63), (14, 7)],
        }
        .prove_in_both_modes();
    }

    #[test]
    fn legacy_t20_registration_rejects_both_m_families_absent() {
        Case {
            words: &[],
            domains: DomainRequest::Exponents([0, 0]),
            live: [0, 0],
            registers: &[(10, 0), (11, 0)],
        }
        .prove_in_both_modes();
    }

    #[test]
    fn legacy_t20_registration_rejects_present_m_domains_may_be_all_padding() {
        Case {
            words: &[],
            domains: DomainRequest::Exponents([3, 1]),
            live: [0, 0],
            registers: &[(10, 0), (11, 0)],
        }
        .prove_in_both_modes();
    }
}

#[test]
fn whir_default_one_direct_record_with_general_absent() {
    // MUL x10, x2, x3: 21 * 3 = 63.
    Case {
        words: &[0x0231_0533],
        domains: DomainRequest::Exponents([1, 0]),
        live: [1, 0],
        registers: &[(10, 63), (11, 0)],
    }
    .prove_in_both_modes();
}

#[test]
fn whir_default_one_general_record_with_direct_absent() {
    // DIV x11, x2, x3: 21 / 3 = 7.
    Case {
        words: &[0x0231_45b3],
        domains: DomainRequest::Exponents([0, 1]),
        live: [0, 1],
        registers: &[(10, 0), (11, 7)],
    }
    .prove_in_both_modes();
}

#[test]
fn whir_default_unequal_live_direct_and_general_domains() {
    // Four MUL destinations x10..x13, followed by DIV x14, x2, x3.
    Case {
        words: &[
            0x0231_0533,
            0x0231_05b3,
            0x0231_0633,
            0x0231_06b3,
            0x0231_4733,
        ],
        domains: DomainRequest::Exponents([3, 1]),
        live: [4, 1],
        registers: &[(10, 63), (11, 63), (12, 63), (13, 63), (14, 7)],
    }
    .prove_in_both_modes();
}

#[test]
fn whir_default_absent_records_ignore_old_padding_domains() {
    for exponents in [[1, 0], [0, 1], [3, 1]] {
        Case {
            words: &[],
            domains: DomainRequest::Exponents(exponents),
            live: [0, 0],
            registers: &[(10, 0), (11, 0)],
        }
        .prove_in_both_modes();
    }
}

#[test]
fn whir_default_reverse_unequal_live_direct_and_general_domains() {
    // MUL x10 followed by DIV destinations x11..x14, all with sources x2, x3.
    Case {
        words: &[
            0x0231_0533,
            0x0231_45b3,
            0x0231_4633,
            0x0231_46b3,
            0x0231_4733,
        ],
        domains: DomainRequest::Exponents([1, 3]),
        live: [1, 4],
        registers: &[(10, 63), (11, 7), (12, 7), (13, 7), (14, 7)],
    }
    .prove_in_both_modes();
}

#[test]
fn whir_default_both_m_families_absent() {
    Case {
        words: &[],
        domains: DomainRequest::Exponents([0, 0]),
        live: [0, 0],
        registers: &[(10, 0), (11, 0)],
    }
    .prove_in_both_modes();
}

#[test]
fn whir_default_empty_records_do_not_add_padding_growth() {
    Case {
        words: &[],
        domains: DomainRequest::FullTracePadding,
        live: [0, 0],
        registers: &[(10, 0), (11, 0)],
    }
    .prove_in_both_modes();
}

mod rv64im_zicclsm_xkeccak_fixture {
    use super::{
        admit_integer, asm, check_squeeze_phases, Addon, AdvicePolicy, BinaryJoltBackend,
        Configuration, ProgramMode, ProofKind, RecordedTranscript, WhirBits,
    };
    use super::{rows, Admission, Single};
    use binary_jolt_verifier::admission::DescriptorPolicy;
    use binary_jolt_verifier::verifier::{replay_bytes, verify, ByteAdmission, VerifyRequest};
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    struct Case<'a> {
        m_words: &'a [u32],
        keccak_exponent: u8,
        registers: &'a [(usize, u64)],
    }

    impl Case<'_> {
        fn roundtrip_both_modes(&self) {
            {
                let configuration = Configuration::RV64I
                    .with(Addon::M)
                    .with(Addon::Zicclsm)
                    .with(Addon::Xkeccak);
                let mut words = vec![
                    asm::auipc(20, 0),
                    asm::addi(20, 20, -8),
                    asm::addi(2, 0, 21),
                    asm::addi(3, 0, 3),
                ];
                words.extend_from_slice(self.m_words);
                words.extend([
                    asm::auipc(18, 1),
                    asm::addi(19, 0, 7),
                    asm::sd(18, 19, 7),
                    asm::ld(22, 18, 7),
                ]);
                if self.keccak_exponent != 0 {
                    words.extend([
                        asm::addi(10, 0, 1),
                        asm::slli(10, 10, 31),
                        asm::addi(10, 10, 1024),
                        asm::addi(11, 10, 256),
                        asm::addi(12, 10, 512),
                        0xc200_000b,
                    ]);
                }
                words.push(asm::jolt_success());
                let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
                for mode in [ProgramMode::Public, ProgramMode::Committed] {
                    let row = rows::fixture(
                        configuration,
                        if mode == ProgramMode::Public { 1 } else { 2 },
                    )
                    .unwrap();
                    let admission =
                        Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
                    let prepared = super::fixture::prepare_elf_padded_with_scheme::<WhirBits>(
                        &elf,
                        configuration,
                        mode,
                        &[],
                        (),
                        Some(9),
                        &admission,
                    );
                    assert_eq!(prepared.witness.trace_exponent().unwrap().get(), 9);
                    assert_eq!(prepared.witness.final_registers().get(22), Some(&7));
                    for &(register, expected) in self.registers {
                        assert_eq!(
                            prepared.witness.final_registers().get(register),
                            Some(&expected),
                            "{mode:?}, register {register}"
                        );
                    }
                    assert_eq!(
                        prepared
                            .preprocessing
                            .program()
                            .metadata()
                            .families
                            .iter()
                            .map(|entry| entry.kind)
                            .collect::<Vec<_>>(),
                        [2, 3, 9, 10]
                    );
                    let result = super::prove(
                        &prepared.preprocessing,
                        &prepared.statement,
                        &prepared.witness,
                        &BinaryJoltBackend::optimized(),
                    );
                    let proof = result.unwrap();
                    let verifier = prepared.preprocessing.verifier();
                    let admitted = admit_integer(
                        &proof,
                        verifier,
                        &prepared.statement,
                        AdvicePolicy::Forbid,
                        None,
                    )
                    .unwrap();
                    let checked = admitted.checked();
                    assert!(admitted.header().counts().is_some());
                    assert_eq!(
                        checked.prepared_integer().unwrap().plan().is_some(),
                        !self.m_words.is_empty()
                    );
                    assert_eq!(
                        admitted.header().exponents(),
                        [0, self.keccak_exponent, 0, 1, 1]
                    );
                    assert_eq!(
                        !checked.families().keccak_ports().is_empty(),
                        self.keccak_exponent != 0
                    );
                    assert!(ProofKind::Integer.read(&proof).is_ok());
                    verify(VerifyRequest::bytes(
                        verifier,
                        &prepared.statement,
                        &proof,
                        ByteAdmission::Execution,
                        Single::default(),
                    ))
                    .unwrap();
                    let recorded = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
                        verifier,
                        &prepared.statement,
                        &proof,
                        ByteAdmission::Integer,
                        Single::default(),
                    ))
                    .unwrap();
                    check_squeeze_phases(&recorded, checked, &proof, mode);
                }
            }
        }
    }

    #[test]
    fn whir_rv64im_zicclsm_xkeccak_fixture_direct_only() {
        Case {
            m_words: &[0x0231_0533],
            keccak_exponent: 0,
            registers: &[(10, 63), (11, 0)],
        }
        .roundtrip_both_modes();
    }

    #[test]
    fn whir_rv64im_zicclsm_xkeccak_fixture_general_only() {
        Case {
            m_words: &[0x0231_45b3],
            keccak_exponent: 0,
            registers: &[(10, 0), (11, 7)],
        }
        .roundtrip_both_modes();
    }

    #[test]
    fn whir_rv64im_zicclsm_xkeccak_fixture_both_independent() {
        Case {
            m_words: &[
                0x0231_0533,
                0x0231_05b3,
                0x0231_0633,
                0x0231_06b3,
                0x0231_4733,
            ],
            keccak_exponent: 0,
            registers: &[(10, 63), (11, 63), (12, 63), (13, 63), (14, 7)],
        }
        .roundtrip_both_modes();
    }

    #[test]
    fn whir_rv64im_zicclsm_xkeccak_fixture_neither_m_family() {
        Case {
            m_words: &[],
            keccak_exponent: 0,
            registers: &[(10, 0), (11, 0)],
        }
        .roundtrip_both_modes();
    }

    #[test]
    fn whir_rv64im_zicclsm_xkeccak_fixture_keccak_without_m_families() {
        Case {
            m_words: &[],
            keccak_exponent: 1,
            registers: &[],
        }
        .roundtrip_both_modes();
    }

    #[test]
    fn whir_rv64im_zicclsm_xkeccak_fixture_keccak_with_independent_m_families() {
        Case {
            m_words: &[
                0x0231_0533,
                0x0231_05b3,
                0x0231_0633,
                0x0231_06b3,
                0x0231_4733,
            ],
            keccak_exponent: 1,
            registers: &[(13, 63), (14, 7)],
        }
        .roundtrip_both_modes();
    }

    #[test]
    fn whir_rv64im_zicclsm_xkeccak_fixture_keccak_with_direct_only() {
        Case {
            m_words: &[0x0231_06b3],
            keccak_exponent: 1,
            registers: &[(13, 63)],
        }
        .roundtrip_both_modes();
    }

    #[test]
    fn whir_rv64im_zicclsm_xkeccak_fixture_keccak_with_general_only() {
        Case {
            m_words: &[0x0231_4733],
            keccak_exponent: 1,
            registers: &[(14, 7)],
        }
        .roundtrip_both_modes();
    }
}
