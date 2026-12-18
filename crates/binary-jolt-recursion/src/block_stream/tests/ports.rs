use super::*;
use binary_jolt_arith::family::capacity::RecordType;

fn has_keccak(header: &Header<'_>) -> bool {
    header
        .records()
        .iter()
        .any(|entry| matches!(entry.ty(), RecordType::Keccak(_)))
}

// keep: (a) both CPU block chunks prove real Keccak calls across the RAM seam
#[test]
fn block_stream_proves_keccak_ports_across_cuts() {
    let guest = || {
        let mut guest = BlockGuest::new();
        guest.call_addresses(DATA);
        guest.pad_to((1 << LOG_T) - 1);
        guest.words.push(KeccakCall::Sha3_256_64.word());
        guest.observe_word(12, 0, SHA3_ZERO[0]);
        guest.words.push(KeccakCall::Sha3_256_64.word());
        guest.observe_word(12, 0, SHA3_ZERO[0]);
        guest
    };
    prove_advised_block(
        guest().request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised"),
        |proofs, _| {
            assert!(proofs.iter().all(has_keccak));
        },
    );
    prove_public_block(
        guest().request(RV64IM_ZICCLSM_XKECCAK, LOG_T, &[]),
        |proof, _| assert!(has_keccak(proof)),
    );
}

// keep: (a) both CPU block chunks prove real Xbigint calls across the RAM seam
#[test]
fn block_stream_proves_xbigint_ports_across_cuts() {
    let mut guest = BlockGuest::new();
    guest.call_addresses(DATA);
    guest.words.extend([
        asm::addi(5, 0, 2),
        asm::addi(6, 0, 7),
        asm::sd(10, 5, 0),
        asm::sd(11, 6, 0),
    ]);
    let call = BigintFlavour::from_slot(0, false).unwrap().word();
    guest.pad_to((1 << LOG_T) - 1);
    guest.words.push(call);
    guest.observe_word(12, 0, 14);
    guest.words.push(call);
    guest.observe_word(12, 0, 14);
    prove_public_block(guest.request(MIXED, LOG_T, &[]), |proof, _| {
        assert!(proof
            .counts()
            .unwrap()
            .counts
            .iter()
            .any(|&count| count != 0));
    });
}

// keep: (a) an advised committed block proves occupied port families and carries a split store into the next chunk
#[test]
fn block_stream_proves_mixed_ports_and_straddles_across_cuts() {
    let mut guest = BlockGuest::new();
    guest.call_addresses(DATA);
    guest.pad_to((1 << LOG_T) - 20);
    guest.words.push(KeccakCall::Sha3_256_64.word());
    guest.observe_word(12, 0, SHA3_ZERO[0]);
    guest.call_addresses(DATA + 256);
    let advice_address = MemoryLayout::try_new(&guest.memory)
        .unwrap()
        .untrusted_advice_start;
    guest.address(19, advice_address);
    guest.words.extend([
        asm::ld(5, 19, 0),
        asm::addi(6, 0, 7),
        asm::sd(10, 5, 0),
        asm::sd(11, 6, 0),
        BigintFlavour::from_slot(0, false).unwrap().word(),
    ]);
    guest.address(18, DATA + 512);
    guest.words.push(asm::addi(6, 0, 0x355));
    guest.pad_to((1 << LOG_T) - 1);
    guest.words.extend([asm::sd(18, 6, 7), asm::ld(7, 18, 7)]);
    guest.observe_register(7, 0x355);
    guest.observe_word(12, 0, 14);
    prove_advised_block(
        guest.request(MIXED, LOG_T, &2_u64.to_le_bytes()),
        |[first, last], _| {
            assert!(has_keccak(first));
            assert!(first
                .counts()
                .unwrap()
                .counts
                .iter()
                .any(|&count| count != 0));
            assert!(first.records().get(RecordType::StraddleStore(10)).is_some());
            assert!(last.records().get(RecordType::StraddleLoad(14)).is_some());
        },
    );
}

// keep: (b) an advised final Keccak chunk with no M records passes the CPU block join
#[test]
fn block_stream_proves_final_chunk_keccak_with_zero_m() {
    const LOG_LATE: u8 = 12;
    let mut guest = BlockGuest::new();
    guest
        .words
        .extend([asm::addi(6, 0, 3), asm::add(7, 6, 6) | 1 << 25]);
    guest.pad_to(1 << LOG_LATE);
    guest.call_addresses(RAM_START_ADDRESS + 0x5000);
    let advice_address = MemoryLayout::try_new(&guest.memory)
        .unwrap()
        .untrusted_advice_start;
    guest.address(12, advice_address + 128);
    guest.words.push(KeccakCall::Sha3_256_64.word());
    guest.observe_word(12, 0, SHA3_ZERO[0]);
    let mut advice = vec![0; 128];
    advice.extend(SHA3_ZERO.into_iter().flat_map(u64::to_le_bytes));
    prove_advised_block(
        guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_LATE, &advice),
        |[first, last], _| {
            assert!(!has_keccak(first));
            assert!(has_keccak(last));
            assert_eq!(
                first.counts().unwrap().integer_counts.iter().sum::<u64>(),
                1
            );
            assert!(last
                .counts()
                .unwrap()
                .integer_counts
                .iter()
                .all(|&count| count == 0));
        },
    );
}

// keep: (c) the block stream starts its source exactly once and releases a verified run
#[test]
fn block_stream_starts_source_once() {
    let mut guest = BlockGuest::new();
    guest.words.push(asm::addi(7, 0, 9));
    guest.observe_register(7, 9);
    let request = guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised");
    let row = rows::continuation_advice_benchmark(request.configuration).unwrap();
    let started = AtomicBool::new(false);
    let mut released = false;
    request
        .prove(
            &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
            &CpuBackend,
            StreamPurpose::Flat(None),
            |source, domains, image| {
                if started.swap(true, Ordering::Relaxed) {
                    return Err("source executed twice from its entry PC".into());
                }
                source.start(domains, image)
            },
            |event| {
                match event {
                    StreamEvent::Chunk(chunk) => assert!(chunk.last),
                    StreamEvent::Released => released = true,
                }
                Ok(())
            },
        )
        .unwrap();
    assert!(started.into_inner());
    assert!(released);
}
