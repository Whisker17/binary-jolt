use super::*;
use keccak::Keccak;

/// Keccak-p[1600, 12]: the last twelve rounds of the `keccak` crate.
fn last_twelve_rounds(state: &[u64; 25]) -> [u64; 25] {
    let mut state = *state;
    Keccak::new().with_p1600::<12>(|f| f(&mut state));
    state
}

fn padded<const N: usize>(words: &[u64]) -> [u64; N] {
    let mut padded = [0; N];
    padded
        .iter_mut()
        .zip(words)
        .for_each(|(slot, &word)| *slot = word);
    padded
}

fn input(call: &PortCycle) -> [u64; 32] {
    let flavour = match call.call {
        PortCall::Keccak(flavour) => Some(flavour),
        PortCall::Bigint(_) => None,
    };
    ExecutionKeccakRecord::input_from_ports(flavour.unwrap(), &call.ports)
}

// keep: (c) S_12 and O against the `keccak` crate's Keccak-f and Keccak-p[1600, 12]
#[test]
fn keccak_port_permutation_matches_the_reference() {
    for state in [[0; 25], words(1), words(77)] {
        let (s12, output) = ExecutionKeccakRecord::permutation(padded(&state));
        let (s12, output) = (state_of(&s12), state_of(&output));
        assert_eq!(output, oracle(&state));
        assert_eq!(last_twelve_rounds(&s12), output);
        assert_ne!(s12, output);
    }
}

// keep: (a) one call per flavour gives its flag, views, bases and increment; padding follows
#[test]
fn keccak_port_records_cover_the_four_flavours() {
    let (state, message, low, high, digest) =
        (words(1), words(30), words(50), words(60), words(70));
    let calls = [
        keccak_f(3, 100, state),
        keccak_f_xor(9, (200, state), (300, message)),
        short_hash(
            KeccakCall::Sha3_256_64,
            12,
            [(400, low), (500, high), (600, digest)],
        ),
        short_hash(
            KeccakCall::Keccak256_64,
            40,
            [(400, low), (500, high), (600, digest)],
        ),
    ];
    let mut xored = state;
    xored
        .iter_mut()
        .zip(message)
        .for_each(|(lane, word)| *lane ^= word);
    let short: [u64; 8] = padded(&[low, high].concat());
    let inputs = [
        state,
        xored,
        short_input(KeccakCall::Sha3_256_64, &short),
        short_input(KeccakCall::Keccak256_64, &short),
    ];
    let bases = [[100, 0, 0], [200, 300, 0], [400, 500, 600], [400, 500, 600]];
    let cycles = [3, 9, 12, 40];
    for (partition, first) in [(KeccakPartition::Sponge, 0), (KeccakPartition::Short, 2)] {
        let shape = KeccakPortShape::new(partition, 2, 22, &reference_layout())
            .unwrap()
            .unwrap();
        let records = shape
            .records(&calls[first..first + 2], &reference_layout())
            .unwrap();
        assert_eq!(records.len(), 512);
        for (local, record) in records.iter().take(2).enumerate() {
            let flavour = first + local;
            let output = oracle(&inputs[flavour]);
            let actual_input = input(&calls[flavour]);
            assert_eq!(state_of(&actual_input), inputs[flavour]);
            assert_eq!(actual_input[25..], [0; 7]);
            assert_eq!(last_twelve_rounds(&state_of(&record.s12)), output);
            assert_eq!(record.flags, std::array::from_fn(|index| index == local));
            assert_eq!(
                (record.cycle, record.bases),
                (cycles[flavour], bases[flavour])
            );
            let increment = if flavour < 2 {
                std::array::from_fn(|word| state[word] ^ output[word])
            } else {
                padded(&std::array::from_fn::<_, 4, _>(|word| {
                    digest[word] ^ output[word]
                }))
            };
            assert_eq!(record.increment, increment);
        }
        assert!(records[2..].iter().all(|record| record == shape.dead()));
    }
}

// keep: (a) KECCAKF_XOR absorbs the x11 message into the x10 state's first 17 lanes
#[test]
fn keccak_port_xor_takes_state_from_x10_and_message_from_x11() {
    let (state, message) = (words(5), words(500));
    let call = keccak_f_xor(1, (700, state), (40, message));
    let record = record(&call).unwrap();
    let expected: [u64; 25] =
        std::array::from_fn(|lane| state[lane] ^ message.get(lane).copied().unwrap_or(0));
    assert_eq!(state_of(&input(&call)), expected);
    assert_eq!(record.bases, [700, 40, 0]);
}

// keep: (a) a short hash's x11 slice fills message slots 4–7 next to the flavour's padding
#[test]
fn keccak_port_short_hash_second_slice_fills_message_slots_four_to_seven() {
    let (low, high) = (words(11), words(22));
    let ranges = [(8, low), (16, high), (24, [0; 4])];
    let sha3 = input(&short_hash(KeccakCall::Sha3_256_64, 1, ranges));
    let keccak = input(&short_hash(KeccakCall::Keccak256_64, 1, ranges));
    assert_eq!(sha3[..8], [low, high].concat());
    assert_eq!(sha3[4..8], high);
    assert_eq!((sha3[8], sha3[16]), (6, 1 << 63));
    let differs: Vec<_> = (0..32).filter(|&lane| sha3[lane] != keccak[lane]).collect();
    assert_eq!(differs, [8]);
    assert_eq!(sha3[8] ^ keccak[8], 7);
}

// keep: (a) padding and an unused port commit zero; the padding record's S_12 and O are the frozen zero-state checkpoints and set exactly their bits
#[test]
fn keccak_port_padding_and_unused_ports_select_zero() {
    let shape = reference_shape(1);
    let records = shape
        .records(&[keccak_f(2, 64, words(3))], &reference_layout())
        .unwrap();
    assert_eq!(
        (records[0].bases, records[0].increment),
        (
            [64, 0, 0],
            std::array::from_fn(
                |lane| words::<25>(3)[lane] ^ ExecutionKeccakRecord::complete(records[0].s12)[lane]
            )
        )
    );
    let base_cells = cells(&shape, 0, &records[0])
        .into_iter()
        .filter(|(segment, _)| (12..16).contains(segment));
    assert_eq!(base_cells.count(), 0);
    let dead = &records[1];
    let expected_output = oracle(&[0; 25]);
    assert_eq!(
        state_of(&ExecutionKeccakRecord::DEAD_OUTPUT),
        expected_output
    );
    assert_eq!(last_twelve_rounds(&state_of(&dead.s12)), expected_output);
    assert_eq!(
        (dead.flags, dead.cycle, dead.bases, dead.increment),
        ([false; 2], 0, [0; 3], [0; 25])
    );
    let mut expected = Vec::new();
    for (segment, stride, view) in [
        (0, 1024, &dead.s12[..16]),
        (1, 512, &dead.s12[16..24]),
        (2, 64, &dead.s12[24..25]),
    ] {
        for (lane, word) in (0_u64..).zip(view) {
            let bits = (0..64).filter(|z| word >> z & 1 == 1);
            expected.extend(bits.map(|z| (segment, z + 64 * lane + stride)));
        }
    }
    let mut actual = cells(&shape, 1, dead);
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);
}

// keep: (a) aliased ranges record the shared pre-call words: an rd range on x10, and an x11 message inside the x10 state
#[test]
fn keccak_port_aliased_ports_use_pre_call_words() {
    let (low, high) = (words(90), words(91));
    let call = short_hash(
        KeccakCall::Keccak256_64,
        1,
        [(40, low), (64, high), (40, low)],
    );
    let hashed = record(&call).unwrap();
    let output = oracle(&short_input(
        KeccakCall::Keccak256_64,
        &padded(&[low, high].concat()),
    ));
    assert_eq!(input(&call)[..4], low);
    assert_eq!(hashed.bases, [40, 64, 40]);
    assert_eq!(
        hashed.increment[..4],
        std::array::from_fn::<_, 4, _>(|word| low[word] ^ output[word])
    );
    // KECCAKF_XOR with the state at word 40 and the message at word 48: message
    // word j is state word 8 + j before the call.
    let state: [u64; 25] = std::array::from_fn(|word| word as u64 + 1);
    let message = [
        9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    ];
    assert_eq!(message, state[8..]);
    let expected_input = [
        8, 8, 8, 8, 8, 8, 8, 24, 24, 24, 24, 24, 24, 24, 24, 8, 8, 18, 19, 20, 21, 22, 23, 24, 25,
    ];
    let output = oracle(&expected_input);
    let mut call = PortCycle {
        cycle: 1,
        call: PortCall::Keccak(KeccakCall::KeccakFXor),
        ports: vec![port(40, &state, Some(&output)), port(48, &message, None)],
    };
    let xored = record(&call).unwrap();
    assert_eq!(state_of(&input(&call)), expected_input);
    assert_eq!(last_twelve_rounds(&state_of(&xored.s12)), output);
    assert_eq!(xored.bases, [40, 48, 0]);
    call.ports[0] = port(40, &expected_input, Some(&output));
    call.ports[0].pre_words = state.to_vec();
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::StateDelta {
            word: 0
        }))
    );
}

// keep: (a) a digest word equal to its pre-call word commits a zero increment and no cell
#[test]
fn keccak_port_unchanged_digest_words_commit_zero_increments() {
    let (low, high) = (words(13), words(14));
    let output = oracle(&short_input(
        KeccakCall::Sha3_256_64,
        &padded(&[low, high].concat()),
    ));
    let digest = [5, output[1], 9, output[3]];
    let call = short_hash(
        KeccakCall::Sha3_256_64,
        1,
        [(8, low), (16, high), (24, digest)],
    );
    let digested = record(&call).unwrap();
    assert_eq!(
        digested.increment[..4],
        [5 ^ output[0], 0, 9 ^ output[2], 0]
    );
    assert!(digested.increment[0] != 0 && digested.increment[2] != 0);
    let shape = KeccakPortShape::new(KeccakPartition::Short, 1, 22, &reference_layout())
        .unwrap()
        .unwrap();
    let mut lanes: Vec<_> = (cells(&shape, 0, &digested).into_iter())
        .filter(|&(segment, _)| segment == 21)
        .map(|(_, local)| local / 64)
        .collect();
    lanes.dedup();
    assert_eq!(lanes, [0, 2]);
}
