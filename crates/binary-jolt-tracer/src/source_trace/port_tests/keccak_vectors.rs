use std::{array, ops::Range};

use binary_jolt_arith::keccak::{KeccakCallExt, KeccakDirection, KeccakPort};
use binary_jolt_arith::records::KeccakRecord;
use binary_jolt_isa::{PortAccess, RecordWords};

use super::{
    setup, Collected, ExecutionDimensions, Infallible, Keccak, KeccakCall, NonZeroUsize, PortCall,
    PortCounts, PortCycle, SourceChunk, SourceChunkSink, SourceTracerBackend, ThreadPoolBuilder,
    JOLT_SUCCESS_WORD,
};

// FIPS 202 Keccak-f[1600], with lanes in x + 5*y order.
pub(in crate::source_trace) fn permute_rounds(state: &mut [u64; 25], rounds: Range<usize>) {
    const ROTATIONS: [u32; 25] = [
        0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56,
        14,
    ];
    const ROUND_CONSTANTS: [u64; 24] = [
        0x0000_0000_0000_0001,
        0x0000_0000_0000_8082,
        0x8000_0000_0000_808a,
        0x8000_0000_8000_8000,
        0x0000_0000_0000_808b,
        0x0000_0000_8000_0001,
        0x8000_0000_8000_8081,
        0x8000_0000_0000_8009,
        0x0000_0000_0000_008a,
        0x0000_0000_0000_0088,
        0x0000_0000_8000_8009,
        0x0000_0000_8000_000a,
        0x0000_0000_8000_808b,
        0x8000_0000_0000_008b,
        0x8000_0000_0000_8089,
        0x8000_0000_0000_8003,
        0x8000_0000_0000_8002,
        0x8000_0000_0000_0080,
        0x0000_0000_0000_800a,
        0x8000_0000_8000_000a,
        0x8000_0000_8000_8081,
        0x8000_0000_0000_8080,
        0x0000_0000_8000_0001,
        0x8000_0000_8000_8008,
    ];
    for &constant in &ROUND_CONSTANTS[rounds] {
        let parity: [u64; 5] = array::from_fn(|x| {
            state
                .iter()
                .skip(x)
                .step_by(5)
                .fold(0, |sum, lane| sum ^ lane)
        });
        let mut rotated = [0; 25];
        for y in 0..5 {
            for x in 0..5 {
                let slot = x + 5 * y;
                let theta = state[slot] ^ parity[(x + 4) % 5] ^ parity[(x + 1) % 5].rotate_left(1);
                rotated[y + 5 * ((2 * x + 3 * y) % 5)] = theta.rotate_left(ROTATIONS[slot]);
            }
        }
        for (row, rotated_row) in state
            .as_chunks_mut::<5>()
            .0
            .iter_mut()
            .zip(rotated.as_chunks::<5>().0)
        {
            for (x, lane) in row.iter_mut().enumerate() {
                *lane = rotated_row[x] ^ (!rotated_row[(x + 1) % 5] & rotated_row[(x + 2) % 5]);
            }
        }
        state[0] ^= constant;
    }
}

fn sample_word(index: usize) -> u64 {
    (0x70b3_c431_217d_58df ^ index as u64).rotate_left(index as u32 % 64)
}

struct KeccakVector {
    input: [u64; 25],
    midpoint: [u64; 25],
    output: [u64; 25],
    message: Vec<u64>,
}

impl KeccakVector {
    fn new(call: KeccakCall, pre_words: &[&[u64]]) -> Self {
        let mut input = [0; 25];
        let message = match call {
            KeccakCall::KeccakF => {
                input.copy_from_slice(pre_words[0]);
                Vec::new()
            }
            KeccakCall::KeccakFXor => {
                input.copy_from_slice(pre_words[0]);
                let message = pre_words[1];
                for (lane, word) in input.iter_mut().zip(message) {
                    *lane ^= word;
                }
                message.to_vec()
            }
            KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64 => {
                let message = [pre_words[0], pre_words[1]].concat();
                input[..8].copy_from_slice(&message);
                input[8] = if call == KeccakCall::Sha3_256_64 {
                    6
                } else {
                    1
                };
                input[16] = 1 << 63;
                message
            }
        };
        let mut midpoint = input;
        permute_rounds(&mut midpoint, 0..12);
        let mut output = midpoint;
        permute_rounds(&mut output, 12..24);
        Self {
            input,
            midpoint,
            output,
            message,
        }
    }

    fn check_descriptor(&self, call: KeccakCall, fact: &PortCycle) {
        let descriptors: Vec<_> = KeccakPort::ALL
            .into_iter()
            .filter_map(|port| call.port(port))
            .collect();
        assert_eq!(descriptors.len(), fact.ports.len());
        let message_slots = call.message_slots();
        assert_eq!(message_slots, 0..self.message.len());
        for (slot, &lane) in self.input.iter().enumerate() {
            let constant = match call {
                KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64
                    if !message_slots.contains(&slot) =>
                {
                    lane
                }
                _ => 0,
            };
            assert_eq!(
                call.initialization_constant(slot),
                constant,
                "{call:?} slot {slot}"
            );
        }
        for (abi_port, snapshot) in fact.call.ports().zip(&fact.ports) {
            // The XOR call's state and message use opposite port orders in the ABI and descriptor.
            let descriptor = descriptors
                .iter()
                .find(|port| port.base_register == usize::from(abi_port.base_register))
                .unwrap();
            let first_slot = abi_port.record_first_word;
            assert_eq!(
                descriptor.slots,
                first_slot..first_slot + snapshot.pre_words.len()
            );
            assert_eq!(descriptor.output, snapshot.xor_deltas.is_some());
            for (slot, &word) in descriptor.slots.clone().zip(&snapshot.pre_words) {
                let (direction, state, message, expected) = match abi_port.access {
                    PortAccess::Read(RecordWords::Message) => (
                        KeccakDirection::Read,
                        u64::MAX,
                        word,
                        Some(self.message[slot]),
                    ),
                    PortAccess::ReadWrite(RecordWords::State | RecordWords::StateXorMessage, _) => {
                        (
                            KeccakDirection::ReadWrite,
                            word,
                            self.message.get(slot).copied().unwrap_or(u64::MAX),
                            Some(self.input[slot]),
                        )
                    }
                    PortAccess::Write(RecordWords::KeccakOutput) => {
                        (KeccakDirection::Write, 0, 0, None)
                    }
                    access => panic!("unexpected Keccak port access: {access:?}"),
                };
                assert_eq!(descriptor.direction, direction);
                assert_eq!(
                    descriptor.input_word(slot, state, message),
                    expected,
                    "{call:?} x{} slot {slot}",
                    descriptor.base_register
                );
            }
        }
    }
}

fn check_flavour(call: KeccakCall, offsets: [usize; 3]) {
    let backend = SourceTracerBackend::default();
    let mut execution = setup(&backend, &[call.word(), JOLT_SUCCESS_WORD]);
    let cpu = &mut execution.cpu;
    let layout = &cpu.ram.jolt_device.memory_layout;
    let heap_start = layout.heap_end - layout.heap_size;
    let first_heap_word = layout.remapped_word_address(heap_start).unwrap();
    let boundary_word = (first_heap_word + 4).next_multiple_of(256);
    let base = layout.get_lowest_address() + 8 * (boundary_word - 4);
    let memory: [u64; 96] = array::from_fn(sample_word);
    for (offset, &word) in memory.iter().enumerate() {
        cpu.ram.store_doubleword_raw(base + 8 * offset as u64, word);
    }
    let addresses = offsets.map(|offset| base + 8 * offset as u64);
    cpu.x[10..13].copy_from_slice(&addresses.map(|address| address as i64));

    let (lengths, writer) = match call {
        KeccakCall::KeccakF => (&[25][..], 0),
        KeccakCall::KeccakFXor => (&[25, 17][..], 0),
        KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64 => (&[4, 4, 4][..], 2),
    };
    let pre_words: Vec<_> = offsets
        .into_iter()
        .zip(lengths)
        .map(|(offset, &len)| &memory[offset..offset + len])
        .collect();
    let vector = KeccakVector::new(call, &pre_words);
    let keccak = Keccak::new();
    let mut full_output = vector.input;
    let mut suffix_output = vector.midpoint;
    keccak.with_f1600(|permute| permute(&mut full_output));
    keccak.with_p1600::<12>(|permute| permute(&mut suffix_output));
    assert_eq!(suffix_output, full_output, "{call:?} midpoint");
    assert_eq!(vector.output, full_output, "{call:?} output");

    let trace = backend
        .stream(execution, Collected::default(), true)
        .unwrap()
        .trace;
    assert_eq!(trace.ports.len(), 1);
    let fact = &trace.ports[0];
    assert_eq!((fact.cycle, fact.call), (0, PortCall::Keccak(call)));
    assert_eq!(fact.ports.len(), pre_words.len());
    let [record] = trace.records.keccak.as_slice() else {
        panic!("expected one Keccak record, got {:?}", trace.records.keccak);
    };
    let lanes = |values: &[u64]| array::from_fn(|slot| values.get(slot).copied().unwrap_or(0));
    assert_eq!(record.cycle, 0);
    assert_eq!(record.flags, array::from_fn(|slot| slot == call as usize));
    assert_eq!(
        KeccakRecord::input_from_ports(call, &fact.ports),
        lanes(&vector.input),
        "{call:?} S0"
    );
    assert_eq!(record.s12, lanes(&vector.midpoint), "{call:?} S12");
    assert_eq!(
        KeccakRecord::complete(record.s12),
        lanes(&vector.output),
        "{call:?} output"
    );
    assert_eq!(
        record.first_addresses,
        array::from_fn(|slot| if slot < lengths.len() {
            addresses[slot]
        } else {
            0
        })
    );
    let increment = array::from_fn(|slot| {
        pre_words[writer]
            .get(slot)
            .map_or(0, |&old| vector.output[slot] ^ old)
    });
    assert_eq!(record.increment, increment, "{call:?} increment");
    for (index, (snapshot, old)) in fact.ports.iter().zip(pre_words).enumerate() {
        assert_eq!(
            snapshot.first_address, addresses[index],
            "{call:?} {offsets:?}"
        );
        assert_eq!(snapshot.pre_words, old, "{call:?} {offsets:?}");
        let deltas = (index == writer).then(|| {
            old.iter()
                .zip(vector.output)
                .map(|(old, new)| old ^ new)
                .collect()
        });
        assert_eq!(snapshot.xor_deltas, deltas, "{call:?} {offsets:?}");
    }
    vector.check_descriptor(call, fact);
}

// keep: (c) independent full and suffix permutations check PR17's round checkpoints.
#[test]
fn keccak_round_ranges_match_full_and_suffix_permutations() {
    for input in [[0; 25], array::from_fn(sample_word)] {
        let mut full = input;
        let mut suffix = input;
        let keccak = Keccak::new();
        keccak.with_f1600(|permute| permute(&mut full));
        keccak.with_p1600::<12>(|permute| permute(&mut suffix));
        let mut reference = input;
        permute_rounds(&mut reference, 0..24);
        assert_eq!(reference, full);
        if input == [0; 25] {
            assert_eq!(reference[0], 0xf125_8f79_40e1_dde7);
        }
        reference = input;
        permute_rounds(&mut reference, 12..24);
        assert_eq!(reference, suffix);
    }
}

// keep: (c) emitted Keccak records match FIPS 202 at rounds 0, 12 and 24 for all flavours.
#[test]
fn keccak_flavour_vectors_match_source_ports_and_descriptor() {
    for call in [
        KeccakCall::KeccakF,
        KeccakCall::KeccakFXor,
        KeccakCall::Sha3_256_64,
        KeccakCall::Keccak256_64,
    ] {
        check_flavour(call, [36, 68, 88]);
    }
}

// keep: (d) PR17 packs RAM bases whose lane addresses carry across digit boundaries.
#[test]
fn keccak_state_ports_cross_word_address_digit_boundaries() {
    // Start four words before the 256-word boundary, then twenty words after it.
    check_flavour(KeccakCall::KeccakF, [0, 36, 68]);
    check_flavour(KeccakCall::KeccakF, [24, 56, 76]);
}

// keep: (d) PR17–18 use pre-call words for overlapping state, message and digest ports.
#[test]
fn keccak_overlapping_message_and_digest_ports_use_pre_call_words() {
    check_flavour(KeccakCall::KeccakFXor, [36, 44, 88]);
    for call in [KeccakCall::Sha3_256_64, KeccakCall::Keccak256_64] {
        check_flavour(call, [36, 68, 36]);
        check_flavour(call, [36, 68, 68]);
    }
}

struct CheckpointChain {
    address: u64,
    input: [u64; 25],
    calls: usize,
}

impl SourceChunkSink for CheckpointChain {
    type Output = usize;
    type Error = Infallible;

    fn push(&mut self, _: SourceChunk) -> Result<(), Self::Error> {
        panic!("the Keccak chain requires port facts");
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        counts: PortCounts,
    ) -> Result<(), Self::Error> {
        assert_eq!(chunk.first_cycle, self.calls);
        assert_eq!(chunk.rows.len(), ports.len());
        assert!(ports.len() <= 1);
        if let [fact] = ports.as_slice() {
            let call = KeccakCall::KeccakF;
            assert_eq!(
                (fact.cycle, fact.call),
                (self.calls, PortCall::Keccak(call))
            );
            let [snapshot] = fact.ports.as_slice() else {
                panic!("KECCAKF has one state port");
            };
            assert_eq!(snapshot.first_address, self.address);
            let vector = KeccakVector::new(call, &[&self.input]);
            assert_eq!(snapshot.pre_words, vector.input, "call {}", self.calls + 1);
            let deltas: Vec<_> = vector
                .input
                .into_iter()
                .zip(vector.output)
                .map(|(old, new)| old ^ new)
                .collect();
            assert_eq!(
                snapshot.xor_deltas.as_deref(),
                Some(deltas.as_slice()),
                "call {}",
                self.calls + 1
            );
            self.input = vector.output;
            self.calls += 1;
        }
        assert_eq!(
            counts,
            PortCounts {
                rows: self.calls,
                words: 25 * self.calls,
                writes: 25 * self.calls
            }
        );
        Ok(())
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<Self::Output, Self::Error> {
        assert_eq!(dimensions.trace_length, self.calls);
        Ok(self.calls)
    }
}

// keep: (d) PR17–18 use ordered checkpoints and cumulative port totals at calls 511–513.
#[test]
fn keccak_checkpoint_chain_preserves_state_and_counts_through_513_calls() {
    const CALLS: usize = 513;
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    pool.install(|| {
        let backend =
            SourceTracerBackend::with_chunk_size(0, 1).with_streaming_rows(NonZeroUsize::MIN);
        let mut words = vec![KeccakCall::KeccakF.word(); CALLS];
        words.push(JOLT_SUCCESS_WORD);
        let mut execution = setup(&backend, &words);
        let cpu = &mut execution.cpu;
        let address = cpu.ram.jolt_device.memory_layout.heap_end - 0x200;
        let input: [u64; 25] = array::from_fn(sample_word);
        cpu.x[10] = address as i64;
        for (index, word) in input.into_iter().enumerate() {
            cpu.ram
                .store_doubleword_raw(address + 8 * index as u64, word);
        }
        let sink = CheckpointChain {
            address,
            input,
            calls: 0,
        };
        let output = backend.stream(execution, sink, true).unwrap();
        assert_eq!(output.trace, CALLS);
    });
}
