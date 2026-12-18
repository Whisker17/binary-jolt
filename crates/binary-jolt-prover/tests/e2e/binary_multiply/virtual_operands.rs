use super::*;
use crate::bitz::support::request;
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_verifier::{
    grinding::RoundBatch,
    transcript::with_recorded_absorb_override,
    verifier::{replay_bytes, ByteAdmission},
};

fn aliased(mode: ProgramMode) -> Prepared {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, 3),
        asm::addi(3, 0, 1),
        asm::addi(4, 0, 5),
        asm::addi(5, 0, 2),
        fixture::binary_word(0xb, 0x60, 0, 2, 2, 4),
        fixture::binary_word(0xb, 0x60, 1, 4, 2, 2),
        fixture::binary_word(0xb, 0x60, 2, 4, 4, 2),
        asm::xor(22, 4, 5),
    ];
    finish(&mut words, 22);
    fixture::prepare_elf(
        &build_elf64(&words, &[], StrtabOrder::GnuLd),
        Configuration::RV64I.with(Addon::Xgf128),
        mode,
        &[],
    )
}

// keep: (a) all three instructions read the old pair when source and destination alias
#[test]
fn xgf128_virtual_operands_preserve_aliased_pairs() {
    for mode in MODES {
        let prepared = aliased(mode);
        // Polynomial convolution modulo X^128 + X^7 + X^2 + X + 1.
        assert_eq!(
            prepared.statement.device.outputs,
            0x1_0004_424b_u64.to_le_bytes()
        );
        let (proof, items) = wire::capture(|| prove(&prepared));
        execution(&prepared, &proof).unwrap();
        let checked = checked(&prepared, &proof);
        for class in 0..3 {
            let entry = checked
                .records()
                .unwrap()
                .get(RecordType::GfMultiply(class))
                .unwrap();
            assert_eq!(entry.count(), Some(1));
        }
        let hosting = checked.hosting().unwrap();
        assert!(hosting.members(RoundBatch::Outer).eq([&[3, 3][..]]));
        assert_eq!(
            wire::ranges(&items, "spartan.outer", "fields").count(),
            6 + checked.log_T()
        );
        assert_eq!(wire::ranges(&items, "spartan.outer", "output").count(), 7);
    }
}

// keep: (a) every Zbc class reads pre-state words with aliased, equal and zero operands
#[test]
fn zbc_virtual_operands_preserve_aliases_and_top_bits() {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(22, 0, 0),
    ];
    for funct3 in [1, 3, 2] {
        for (rd, right) in [(2, 4), (4, 4), (8, 2), (8, 0)] {
            words.extend([
                asm::addi(2, 0, 1),
                asm::slli(2, 2, 63),
                asm::addi(2, 2, 1),
                asm::addi(4, 0, -1),
                fixture::binary_word(0x33, 5, funct3, rd, 2, right),
                asm::slli(22, 22, 1),
                asm::add(22, 22, rd),
            ]);
        }
    }
    finish(&mut words, 22);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    for mode in MODES {
        let prepared = fixture::prepare_elf(&elf, Configuration::RV64I.with(Addon::Zbc), mode, &[]);
        // Fold the three windows of each unreduced polynomial convolution into x22.
        assert_eq!(
            prepared.statement.device.outputs,
            0xffff_ffff_ffff_f528_u64.to_le_bytes()
        );
        let (proof, items) = wire::capture(|| prove(&prepared));
        execution(&prepared, &proof).unwrap();
        let checked = checked(&prepared, &proof);
        for class in 0..3 {
            let entry = checked
                .records()
                .unwrap()
                .get(RecordType::CarrylessMultiply(class))
                .unwrap();
            assert_eq!(entry.count(), Some(4));
        }
        assert!(checked
            .hosting()
            .unwrap()
            .members(RoundBatch::Outer)
            .eq([&[3; 4][..]]));
        assert_eq!(wire::ranges(&items, "spartan.outer", "output").count(), 7);
        assert!(cutover::cycles(&prepared, &proof)
            .output
            .reflected
            .is_none());
    }
}

// keep: (a) binary coverage composes with RV64M advice and the Keccak memory port
#[test]
fn zbc_and_xgf128_share_the_gather_with_m_and_keccak() {
    use crate::bitz::support::population::{advice_counts, Population};
    let prepared = Population {
        log_t: 8,
        ..Population::new(Configuration::ALL_ON, ProgramMode::Public)
    }
    .prepare();
    assert_eq!(advice_counts(&prepared.witness), [1, 3, 3, 1, 0]);
    let (proof, items) = wire::capture(|| prove(&prepared));
    execution(&prepared, &proof).unwrap();
    assert_eq!(
        wire::ranges(&items, "binary.coverage", "fields")
            .map(|range| range.len())
            .sum::<usize>(),
        32
    );
}

// keep: (e) exchanging the Horner factors preserves their product but changes their trace sources
#[test]
fn horner_rejects_swapped_operand_roles() {
    let words = [
        asm::addi(2, 0, 3),
        asm::addi(3, 0, 1),
        asm::addi(4, 0, 5),
        asm::addi(6, 0, 7),
        asm::addi(7, 0, 2),
        fixture::binary_word(0xb, 0x60, 2, 6, 2, 4),
        asm::jolt_success(),
    ];
    let prepared = fixture::prepare_elf(
        &build_elf64(&words, &[], StrtabOrder::GnuLd),
        Configuration::RV64I.with(Addon::Xgf128),
        ProgramMode::Public,
        &[],
    );
    rejects_forgery(prepared, &[Forgery::SwapFactors]);
}

// keep: (e) shifting a term between the written word and H cannot pass the virtual gather
#[test]
fn zbc_gather_rejects_a_balanced_product_split() {
    let prepared = fixture::prepare(Configuration::RV64I.with(Addon::Zbc), ProgramMode::Public);
    rejects_forgery(prepared, &[Forgery::Toggle([0, 0, 1, 1])]);
}

// keep: (e) moving the same field element between P_v and c_hi keeps the product valid
#[test]
fn xgf128_gather_rejects_a_balanced_product_split() {
    rejects_forgery(
        aliased(ProgramMode::Public),
        &[Forgery::Toggle([0, 0, 1, 1])],
    );
}

// keep: (e) changing either factor of a zero product must fail at the gather
#[test]
fn xgf128_gather_rejects_forged_operands_of_a_zero_product() {
    let prepared = fixture::prepare_pair_at_trace_end(ProgramMode::Public);
    rejects_forgery(
        prepared,
        &[Forgery::Toggle([1, 0, 0, 0]), Forgery::Toggle([0, 1, 0, 0])],
    );
}

enum Forgery {
    SwapFactors,
    Toggle([u8; 4]),
}

fn rejects_forgery(prepared: Prepared, changes: &[Forgery]) {
    // Keep every downstream draw and grind fixed to isolate the two endpoint claims.
    with_recorded_absorb_override(
        |bytes| {
            if bytes.len() != 8 {
                bytes.fill(0);
            }
        },
        || {
            let ((proof, _), items) = wire::capture(|| {
                prove_with_transcript::<TransparentBits, RecordedTranscript>(
                    &prepared.preprocessing,
                    &prepared.statement,
                    &prepared.witness,
                    &BinaryJoltBackend::optimized(),
                )
                .unwrap()
            });
            let verify = |bytes: &[u8]| {
                replay_bytes::<RecordedTranscript, _>(request(
                    &prepared,
                    bytes,
                    ByteAdmission::Execution,
                ))
                .map(drop)
            };
            verify(&proof).unwrap();
            let [_, _, _, a, b, pv, hi]: [_; 7] = wire::ranges(&items, "spartan.outer", "output")
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            for change in changes {
                let mut forged = proof.clone();
                match change {
                    Forgery::SwapFactors => {
                        assert_eq!(
                            wire::values(&proof, a.clone()),
                            [F128::from_raw((2 << 64) | 7)]
                        );
                        assert_eq!(
                            wire::values(&proof, b.clone()),
                            [F128::from_raw((1 << 64) | 3)]
                        );
                        for (left, right) in a.clone().zip(b.clone()) {
                            forged.swap(left, right);
                        }
                    }
                    Forgery::Toggle(bits) => {
                        for (range, &bit) in [&a, &b, &pv, &hi].into_iter().zip(bits) {
                            forged[range.start + 8] ^= bit;
                        }
                    }
                }
                let error = verify(&forged).unwrap_err();
                assert!(
                    matches!(
                        error,
                        BinaryJoltVerifierError::Batch {
                            batch: "router.cycles",
                            ..
                        }
                    ),
                    "{error:?}"
                );
            }
        },
    );
}
