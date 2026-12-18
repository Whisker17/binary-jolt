use super::*;
use binary_jolt_isa::BigintFlavour;

fn sha3() -> PortCycle {
    short_hash(
        KeccakCall::Sha3_256_64,
        1,
        [(8, words(1)), (16, words(2)), (24, words(3))],
    )
}

// keep: (e) an rd delta other than pre XOR O[0..4] has no record
#[test]
fn keccak_port_record_rejects_a_digest_delta_other_than_old_xor_output() {
    let mut call = sha3();
    call.ports[2].xor_deltas.as_mut().unwrap()[2] ^= 1;
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::DigestDelta {
            word: 2
        }))
    );
}

// keep: (e) a state delta other than In XOR O has no record, for both state flavours
#[test]
fn keccak_port_record_rejects_a_state_delta_other_than_old_xor_output() {
    let mut call = keccak_f(1, 8, words(4));
    call.ports[0].xor_deltas.as_mut().unwrap()[7] ^= 1 << 40;
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::StateDelta {
            word: 7
        }))
    );
    let mut call = keccak_f_xor(1, (8, words(4)), (40, words(5)));
    call.ports[0].xor_deltas.as_mut().unwrap()[24] ^= 1;
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::StateDelta {
            word: 24
        }))
    );
}

// keep: (e) a read port carrying deltas, or a writing port without them, has no record
#[test]
fn keccak_port_record_rejects_deltas_on_read_ports_and_missing_deltas_on_writes() {
    let mut call = sha3();
    call.ports[1].xor_deltas = Some(vec![0; 4]);
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::DeltaOnRead {
            port: 1
        }))
    );
    let mut call = sha3();
    call.ports[2].xor_deltas = None;
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::MissingDelta {
            port: 2
        }))
    );
    let mut call = keccak_f(1, 8, words(4));
    call.ports[0].xor_deltas = None;
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::MissingDelta {
            port: 0
        }))
    );
}

// keep: (e) ranges whose port or word counts differ from the flavour table have no record
#[test]
fn keccak_port_record_rejects_word_counts_off_the_flavour_table() {
    let mut call = keccak_f(1, 8, words(4));
    call.ports[0].pre_words.truncate(24);
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::WordCount {
            port: 0
        }))
    );
    let mut call = keccak_f(1, 8, words(4));
    call.ports[0].xor_deltas.as_mut().unwrap().push(0);
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::WordCount {
            port: 0
        }))
    );
    let mut call = sha3();
    call.ports[1].pre_words.push(0);
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::WordCount {
            port: 1
        }))
    );
    let mut call = sha3();
    call.ports.truncate(2);
    assert_eq!(
        record(&call),
        Err(KeccakPortError::Record(KeccakRecordError::PortCount {
            expected: 3,
            actual: 2
        }))
    );
}

// keep: (e) a range below L, off word alignment, or ending past 2^{log K_ram} words has no base
#[test]
fn keccak_port_record_rejects_a_base_past_the_ram_domain() {
    let last = (1 << 20) - 25;
    assert_eq!(
        record(&keccak_f(1, last, words(4))).unwrap().bases,
        [last as usize, 0, 0]
    );
    assert_eq!(
        record(&keccak_f(1, last + 1, words(4))),
        Err(KeccakPortError::Base { port: 0 })
    );
    let mut below = keccak_f(1, 0, words(4));
    below.ports[0].first_address -= 8;
    assert_eq!(record(&below), Err(KeccakPortError::Base { port: 0 }));
    let mut misaligned = sha3();
    misaligned.ports[1].first_address += 4;
    assert_eq!(record(&misaligned), Err(KeccakPortError::Base { port: 1 }));
    let digest = short_hash(
        KeccakCall::Keccak256_64,
        1,
        [(8, words(1)), (16, words(2)), ((1 << 20) - 3, words(3))],
    );
    assert_eq!(record(&digest), Err(KeccakPortError::Base { port: 2 }));
}

// keep: (e) a layout whose RAM chunks differ from the shape's bases has no record, before the
// call is decoded
#[test]
fn keccak_port_record_rejects_a_layout_other_than_the_shapes() {
    let shape = reference_shape(1);
    let narrow = Layout::new(8, 6, LOWEST).unwrap();
    let narrow_error = Some(KeccakPortError::RamLayout {
        shape: vec![4; 5],
        layout: vec![3, 3],
    });
    let call = keccak_f(1, 64, words(4));
    assert_eq!(place(&call, &shape, &narrow).err(), narrow_error);
    assert_eq!(
        shape.records(std::slice::from_ref(&call), &narrow).err(),
        narrow_error
    );
    let bigint = PortCycle {
        cycle: 1,
        call: PortCall::Bigint(BigintFlavour::from_slot(0, false).unwrap()),
        ports: Vec::new(),
    };
    assert_eq!(place(&bigint, &shape, &narrow).err(), narrow_error);
    let mut portless = call.clone();
    portless.ports.clear();
    assert_eq!(place(&portless, &shape, &narrow).err(), narrow_error);
    let native = Layout::new(8, 20, LOWEST).unwrap();
    assert_eq!(
        place(&call, &shape, &native),
        Err(KeccakPortError::RamLayout {
            shape: vec![4; 5],
            layout: vec![5; 4],
        })
    );
    assert_eq!(record(&call).unwrap().bases, [64, 0, 0]);
}

// keep: (e) the record list rejects calls out of cycle order, past the cycle domain, or past 2^{m_K}
#[test]
fn keccak_port_records_reject_unordered_or_excess_calls() {
    let shape = reference_shape(1);
    let layout = reference_layout();
    let state = words(4);
    let repeated = [
        keccak_f(5, 8, state),
        keccak_f(6, 8, state),
        keccak_f(6, 8, state),
    ];
    assert_eq!(
        shape.records(&repeated, &layout),
        Err(KeccakPortError::Unordered { call: 2 })
    );
    let descending = [keccak_f(5, 8, state), keccak_f(4, 8, state)];
    assert_eq!(
        shape.records(&descending, &layout),
        Err(KeccakPortError::Unordered { call: 1 })
    );
    let late = [keccak_f(1 << 22, 8, state)];
    assert_eq!(
        shape.records(&late, &layout),
        Err(KeccakPortError::Cycle { cycle: 1 << 22 })
    );
    let excess: Vec<_> = (0..513).map(|cycle| keccak_f(cycle, 8, state)).collect();
    assert_eq!(
        shape.records(&excess, &layout),
        Err(KeccakPortError::Excess {
            calls: 513,
            records: 512
        })
    );
}
