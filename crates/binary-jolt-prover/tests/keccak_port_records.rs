//! Port-era Keccak records from a traced guest with one call of each flavour:
//! the records, their projection onto the port members' committed data, and
//! the members' claimed sums.
#![cfg(not(target_os = "zkvm"))]
#![cfg(feature = "test-utils")]
#![expect(
    non_snake_case,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "fixture failures fail the test"
)]

#[expect(
    dead_code,
    reason = "the instruction fixture module serves several test suites"
)]
#[path = "../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[cfg(not(target_os = "zkvm"))]
#[path = "keccak_port_records/link.rs"]
mod link;
#[path = "keccak_port_records/members.rs"]
mod members;
#[path = "support/port_expansion.rs"]
mod port_expansion;
#[path = "support/segment_columns.rs"]
mod segment_columns;
#[expect(
    dead_code,
    reason = "the shared replay module also serves fixtures without protected words"
)]
#[path = "support/segment_replay.rs"]
mod segment_replay;
#[path = "keccak_port_records/trace.rs"]
mod trace;
#[path = "keccak_port_records/writer.rs"]
mod writer;

use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::records::KeccakRecord;
use binary_jolt_isa::{KeccakCall, PortCall};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::link::keccak::port_record::port_records;
use binary_jolt_prover::stages::link::ports::PortWitness;
use binary_jolt_verifier::stages::link::keccak_port::{KeccakPortRecord, KeccakPortShape};
use binary_jolt_verifier::stages::reduce::ports::FamilyLowering;
use members::Draws;
use sha3::{Digest, Keccak256, Sha3_256};
use trace::{Traced, ALIASED, DIGEST, STATE, XOR_STATE};

const FLAVOURS: [KeccakCall; 4] = [
    KeccakCall::KeccakF,
    KeccakCall::KeccakFXor,
    KeccakCall::Sha3_256_64,
    KeccakCall::Keccak256_64,
];

fn records(
    traced: &Traced,
    partition: KeccakPartition,
) -> (KeccakPortShape, Vec<KeccakPortRecord>) {
    let calls = traced.calls.iter()
        .filter(|facts| matches!(facts.call, PortCall::Keccak(call) if KeccakPartition::of(call) == partition))
        .cloned()
        .collect::<Vec<_>>();
    let shape = KeccakPortShape::new(partition, calls.len(), traced.log_T, &traced.layout)
        .unwrap()
        .unwrap();
    let records = shape.records(&calls, &traced.layout).unwrap();
    (shape, records)
}

/// The little-endian words of a 32-byte digest.
fn digest_words(digest: &[u8]) -> Vec<u64> {
    digest
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| u64::from_le_bytes(*bytes))
        .collect()
}

// keep: (a) traced calls of all four flavours give records whose outputs are the guest's final RAM and the sha3 crate's digests
#[test]
fn traced_keccak_port_calls_build_records_for_all_four_flavours() {
    let traced = trace::trace();
    let flavours: Vec<_> = traced.calls.iter().map(|call| call.call).collect();
    assert_eq!(flavours, FLAVOURS.map(PortCall::Keccak));
    let (short_shape, short) = records(&traced, KeccakPartition::Short);
    let (sponge_shape, sponge) = records(&traced, KeccakPartition::Sponge);
    for (shape, records, cycles, bases) in [
        (
            sponge_shape,
            &sponge,
            [14, 17],
            [[2560, 0, 0], [2592, 2600, 0]],
        ),
        (
            short_shape,
            &short,
            [21, 24],
            [[2656, 2660, 2664], [2672, 2660, 2672]],
        ),
    ] {
        assert_eq!((shape.record_bits(), records.len()), (9, 512));
        for (flavour, record) in records.iter().take(2).enumerate() {
            assert_eq!(record.flags, std::array::from_fn(|index| index == flavour));
            assert_eq!(
                (record.cycle, record.bases),
                (cycles[flavour], bases[flavour])
            );
        }
        assert!(records[2..].iter().all(|record| record == shape.dead()));
    }
    let [keccak_f, xor, sha3, keccak] = [&sponge[0], &sponge[1], &short[0], &short[1]];
    assert_eq!(
        KeccakRecord::complete(keccak_f.s12)[..25],
        *traced.after(STATE, 25)
    );
    assert_eq!(
        KeccakRecord::complete(xor.s12)[..25],
        *traced.after(XOR_STATE, 25)
    );
    // The message is state words 8–24 before the call: the stores at state
    // words 8, 20 and 24.
    let mut message = [0; 17];
    (message[0], message[12], message[16]) = (0x5a5, 0x5a5, (-3_i64) as u64);
    assert_eq!(traced.calls[1].ports[1].pre_words, message);
    assert_eq!(
        KeccakRecord::complete(sha3.s12)[..4],
        *traced.after(DIGEST, 4)
    );
    assert_eq!(
        KeccakRecord::complete(keccak.s12)[..4],
        *traced.after(ALIASED, 4)
    );
    let message: Vec<u8> = traced.calls[2].ports[..2]
        .iter()
        .flat_map(|port| &port.pre_words)
        .flat_map(|word| word.to_le_bytes())
        .collect();
    assert_eq!(
        KeccakRecord::complete(sha3.s12)[..4],
        digest_words(&Sha3_256::digest(&message))
    );
    let message: Vec<u8> = traced.calls[3].ports[..2]
        .iter()
        .flat_map(|port| &port.pre_words)
        .flat_map(|word| word.to_le_bytes())
        .collect();
    assert_eq!(
        KeccakRecord::complete(keccak.s12)[..4],
        digest_words(&Keccak256::digest(&message))
    );
}

/// One packed pointer of this guest: each chunk's `(value shift, width,
/// packed offset)` and each span's `(PR14 segment, first packed cell, log width)`.
struct Packed {
    chunks: &'static [(u32, u32, usize)],
    spans: &'static [(usize, usize, u32)],
}

/// `log T = 5`: one 5-bit cycle chunk of 31 cells in spans of 16, 8, 4, 2 and 1.
const CYCLE: Packed = Packed {
    chunks: &[(0, 5, 0)],
    spans: &[(3, 0, 4), (4, 16, 3), (5, 24, 2), (6, 28, 1), (7, 30, 0)],
};

/// `log K_ram = 12`: three 4-bit base chunks of 45 cells in spans of 32, 8, 4
/// and 1, the rs1 base from segment 8 and each later base four segments on.
fn base(port: usize) -> Packed {
    const SPANS: [[(usize, usize, u32); 4]; 2] = [
        [(8, 0, 5), (9, 32, 3), (10, 40, 2), (11, 44, 0)],
        [(12, 0, 5), (13, 32, 3), (14, 40, 2), (15, 44, 0)],
    ];
    Packed {
        chunks: &[(0, 4, 0), (4, 4, 15), (8, 4, 30)],
        spans: &SPANS[port],
    }
}

// keep: (c) every projected word bit, flag and pointer digit is set at its literal PR14 coordinates, and no other cell is set
#[test]
fn projected_port_records_match_committed_cells() {
    let traced = trace::trace();
    let (shape, records) = records(&traced, KeccakPartition::Sponge);
    let buffers = writer::write(&shape, &records);
    assert_eq!(buffers.len(), 20);
    let projected = port_records(shape.partition(), &records).unwrap();
    let mut set = 0;
    for (g, (record, data)) in projected.iter().zip(&records).enumerate() {
        assert_eq!(record.words.len(), 1);
        let delta = &record.words[0].1;
        for (segment, bits, words) in [
            (0, 10, &data.s12[..16]),
            (1, 9, &data.s12[16..24]),
            (2, 6, &data.s12[24..25]),
            (17, 10, &delta[..16]),
            (18, 9, &delta[16..24]),
            (19, 6, &delta[24..25]),
        ] {
            for (lane, word) in words.iter().enumerate() {
                for z in 0..64 {
                    let cell = buffers[segment][z + 64 * lane + (g << bits)];
                    assert_eq!(cell, word >> z & 1 == 1, "segment {segment}");
                }
                set += word.count_ones() as usize;
            }
        }
        for flag in 0..2 {
            assert_eq!(buffers[16][flag + 2 * g], record.flavour == Some(flag));
        }
        set += usize::from(record.flavour.is_some());
        let pointers = [(CYCLE, record.cycle)]
            .into_iter()
            .chain((0..2).map(|port| (base(port), record.bases[port])));
        for (pointer, value) in pointers {
            for &(shift, width, offset) in pointer.chunks {
                let digit = (value >> shift) & ((1 << width) - 1);
                for v in 1..1 << width {
                    let cell = offset + v - 1;
                    let &(segment, start, log_width) = (pointer.spans.iter())
                        .find(|&&(_, start, log_width)| {
                            (start..start + (1 << log_width)).contains(&cell)
                        })
                        .unwrap();
                    let local = cell - start + (g << log_width);
                    assert_eq!(buffers[segment][local], v == digit, "segment {segment}");
                }
                set += usize::from(digit != 0);
            }
        }
    }
    assert_eq!(buffers.iter().flatten().filter(|&&cell| cell).count(), set);
}

// keep: (c) the traced records' member tables sum to the claims RAM semantics gives, under the shape's family
#[test]
fn keccak_port_records_satisfy_the_port_members() {
    let traced = trace::trace();
    let (shape, records) = records(&traced, KeccakPartition::Sponge);
    let lowering =
        FamilyLowering::new(&shape.partition().flavours().map(PortCall::Keccak)).unwrap();
    let family = shape.port_family(lowering, traced.layout.clone()).unwrap();
    let projected = port_records(shape.partition(), &records).unwrap();
    let draws = Draws::new(&family, 0x3c6e_f372);
    let pushed = |port, _, row| draws.pushed(port, row);
    let witness = PortWitness {
        family: &family,
        points: &draws.points,
        records: &projected,
        mirror: Some(&draws.mirror),
        pushed: &pushed,
    };
    let members = draws.members(&family);
    assert_eq!(members.len(), 4);
    let provers = witness
        .family(&members.iter().collect::<Vec<_>>())
        .unwrap()
        .provers;
    assert_eq!(provers.len(), members.len());
    for (member, prover) in members.iter().zip(&provers) {
        let relation = member.check().relation();
        let claim = prover.input_claim();
        assert_eq!(
            claim,
            draws.target(
                relation,
                &family,
                &traced.calls[..2],
                traced.layout.lowest_address()
            ),
            "{relation:?}"
        );
    }
}
