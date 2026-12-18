use super::*;

// keep: (a) narrow stores may preserve live or unused advice
#[test]
fn same_value_narrow_stores_preserve_advice_and_unused_capacity() {
    let bytes = [0; 9];
    for offset in [0, 8, 31, 63] {
        let fixture = Fixture::new(&bytes, 64, 7, Some(offset), true);
        let proof = fixture.proof(&bytes);
        fixture
            .verify(&proof, Single(AdvicePolicy::Require))
            .unwrap();
    }
}

// keep: (e) restoring a protected word cannot hide a write that changed it
#[test]
fn protected_ranges_accept_same_values_and_reject_changes_even_when_restored() {
    // Empty public/trusted inputs still reserve protected words.
    let bytes = 0x1b_u64.to_le_bytes();
    for (target, width) in [(0, 1), (1, 2), (2, 4), (3, 8), (4, 4), (5, 8)] {
        for change in [false, true] {
            let fixture = Fixture::with_program(
                &bytes,
                MemoryConfig {
                    max_input_size: 8,
                    max_output_size: 64,
                    max_trusted_advice_size: 8,
                    max_untrusted_advice_size: 64,
                    stack_size: 256,
                    heap_size: 0x2000,
                    program_size: Some(0x1000),
                },
                7,
                true,
                false,
                |memory, words| {
                    let destination = match target {
                        0 => memory.input_start,
                        1 => memory.trusted_advice_start,
                        2 => memory.untrusted_advice_start,
                        3 => memory.untrusted_advice_end - 8,
                        4 => RAM_START_ADDRESS,
                        5 => memory.stack_end,
                        _ => unreachable!(),
                    };
                    address(words, 9, destination);
                    words.push(asm::ld(7, 9, 0));
                    words.push(asm::xori(8, 7, i32::from(change)));
                    let store = match width {
                        1 => asm::sb,
                        2 => asm::sh,
                        4 => asm::sw,
                        8 => asm::sd,
                        _ => unreachable!(),
                    };
                    words.push(store(9, 8, 0));
                    if change {
                        words.push(store(9, 7, 0));
                    }
                },
            );
            let result = fixture.try_proof(&bytes);
            if change {
                assert!(result.is_err(), "target {target}, width {width}");
            } else {
                fixture
                    .verify(&result.unwrap(), Single(AdvicePolicy::Require))
                    .unwrap();
            }
        }
    }
    let outside = Fixture::with_program(
        &bytes,
        MemoryConfig {
            max_input_size: 0,
            max_output_size: 64,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 64,
            stack_size: 256,
            heap_size: 0x2000,
            program_size: Some(0x1000),
        },
        7,
        true,
        false,
        |memory, words| {
            address(words, 9, memory.output_start);
            words.extend([asm::addi(8, 0, 0x55), asm::sd(9, 8, 0)]);
        },
    );
    let proof = outside.proof(&bytes);
    assert_eq!(outside.statement.device.outputs[0], 0x55);
    outside
        .verify(&proof, Single(AdvicePolicy::Require))
        .unwrap();
}

// keep: (c) the masked opening matches an independent bit sum even with poisoned padding
#[test]
fn masked_reduction_ignores_poisoned_partial_and_padding_bits() {
    for (capacity, bytes) in [
        (8, vec![0x91; 1]),
        (16, vec![0x82; 9]),
        (64, vec![0x73; 32]),
    ] {
        let memory = MemoryLayout::try_new(&MemoryConfig {
            max_untrusted_advice_size: capacity,
            max_trusted_advice_size: 0,
            program_size: Some(4096),
            ..MemoryConfig::default()
        })
        .unwrap();
        let region = AdviceRegion::new(&memory, bytes.len() as u64).unwrap();
        let address: Vec<_> = (0..12).map(|i| F128::from_raw(5 + i * 17)).collect();
        let bit: Vec<_> = (0..6).map(|i| F128::from_raw(9 + i * 13)).collect();
        let expected = bytes
            .iter()
            .enumerate()
            .flat_map(|(byte, &value)| {
                let address = &address;
                let bit = &bit;
                (0..8).map(move |b| {
                    if value >> b & 1 == 0 {
                        F128::zero()
                    } else {
                        eq_index(address, region.start_word() as usize + byte / 8).unwrap()
                            * eq_index(bit, byte % 8 * 8 + b).unwrap()
                    }
                })
            })
            .sum::<F128>();
        let mut rows = vec![[u64::MAX; 4]; 1_usize << region.geometry().log_rows];
        for (index, &byte) in bytes.iter().enumerate() {
            let word = &mut rows[index / 32][index / 8 % 4];
            let shift = index % 8 * 8;
            *word = (*word & !(0xff_u64 << shift)) | (u64::from(byte as u8) << shift);
        }
        let mut prover: BinaryJoltTranscript = region.commit_session().unwrap();
        let (proof, claim) = advice::prove(&region, &rows, &address, &bit, &mut prover).unwrap();
        assert_eq!(proof.evaluation, expected);
        let wire = proof.write::<BinaryJoltTranscript>(&region).unwrap();
        assert_eq!(
            wire.len(),
            16 * (1 + proof.columns.len() + DEGREE * usize::from(region.log_words()))
                + 8 * proof.rounds.pow_nonces.len()
        );
        let proof = AdviceReductionProof::read::<BinaryJoltTranscript>(&wire, &region).unwrap();
        let mut verifier: BinaryJoltTranscript = region.commit_session().unwrap();
        let (evaluation, checked_claim) =
            reduction::verify(&region, &address, &bit, &proof, &mut verifier).unwrap();
        assert_eq!(evaluation, expected);
        assert_eq!(checked_claim, claim);
        let mut changed = proof;
        changed.columns[0] += F128::one();
        let mut verifier: BinaryJoltTranscript = region.commit_session().unwrap();
        assert!(reduction::verify(&region, &address, &bit, &changed, &mut verifier).is_err());
    }
}

// keep: (c) exhaustive address projection checks every suffix of the protected mask
#[test]
fn protected_mask_matches_full_boolean_address_projection() {
    let memory = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 8,
        max_trusted_advice_size: 16,
        max_untrusted_advice_size: 64,
        program_size: Some(37),
        stack_size: 0,
        heap_size: 0,
        ..MemoryConfig::default()
    })
    .unwrap();
    let domain = 1024;
    let pc_base = RAM_START_ADDRESS + 4;
    let mask = ProtectedWords::new(&memory, pc_base, 5, domain).unwrap();
    let point: Vec<_> = (0..10).map(|i| F128::from_raw(5 + 17 * i)).collect();
    let regions = [
        memory.input_start..memory.input_end,
        memory.trusted_advice_start..memory.trusted_advice_end,
        memory.untrusted_advice_start..memory.untrusted_advice_end,
        pc_base..pc_base + 20,
        memory.stack_end..memory.stack_end + 128,
    ];
    let lowest = memory.get_lowest_address();
    let covered = |index: u64| {
        let first = u128::from(lowest) + 8 * u128::from(index);
        regions
            .iter()
            .any(|region| first < u128::from(region.end) && first + 8 > u128::from(region.start))
    };
    assert!(mask.contains(0));
    let mut extension = WordMask::new(mask.ranges());
    for bound in 0..=point.len() {
        for suffix in 0..(domain >> bound) {
            let expected: F128 = (0..1_u64 << bound)
                .filter(|low| covered((suffix << bound) | low))
                .map(|low| eq_index(&point[..bound], low as usize).unwrap())
                .sum();
            assert_eq!(extension.at_suffix(suffix), expected);
        }
        if let Some(coordinate) = point.get(bound) {
            extension.bind_low(*coordinate);
        }
    }
    for index in 0..domain {
        assert_eq!(mask.contains(index), covered(index));
    }
    let clipped = ProtectedWords::new(&memory, pc_base, 5, 4).unwrap();
    assert_eq!(clipped.ranges(), std::slice::from_ref(&(0..4)));
}
