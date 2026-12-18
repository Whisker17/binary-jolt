#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "fixture setup and fixed-length test vectors"
)]

use super::{field_count, read_exit, PortExit};
use crate::bitz::bigint::{BigintClassPlacement, BigintPlacement, BigintPortTiles};
use crate::bitz::bridge::bigint::{BigintBridgeProof, BigintCycleValues};
use crate::bitz::exponent::claims::{BitClaim, ClaimKind, TensorTerm};
use crate::bitz::leaves::compile;
use crate::bitz::piop::{BigintCounts, IntegerLayout};
use crate::bitz::plan::{BitzVersion, IntegerClass, Layout, Levels};
use crate::bitz::proof::wire::{write_values, Reader};
use crate::points::{equality_table, lift};
use crate::proof::stream::{Channel, Stream};
use crate::stages::hosted::PrefixExit;
use crate::stages::memory::read::ports::{RamMemoryRead, RamReadPorts};
use crate::stages::memory::read::RamPortPlan;
use crate::transcript::recorded_fixture;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_transcript::sumcheck::append_scheduled_round;
use jolt_field::F128;
use jolt_sumcheck::grind_round;
use jolt_transcript::{Encoding, FieldTranscript, Transcript, TranscriptEvent};

const EXIT: u128 = 0x1357_9bdf_2468_ace0_0fed_cba9_8765_4321;
const MEMORY: u128 = 0x0f0f_1234_5678_9abc_def0_1122_3344_5566;
const DELTAS: [u128; 2] = [
    0x7777_0000_aaaa_5555_1111_2222_3333_4444,
    0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
];

/// One class of ordinal `ordinal`; in port mode it carries tiles.
fn class(ordinal: usize, ported: bool) -> BigintClassPlacement {
    BigintClassPlacement {
        ordinal,
        live: 3,
        rects: Vec::new(),
        pointer: None,
        ports: ported.then(|| BigintPortTiles {
            bases: Vec::new(),
            delta: vec![Rect {
                column: 0,
                row: 0,
                log_columns: 0,
                log_rows: 0,
            }],
            writer: 1,
            words: 4,
            lane_bits: 2,
            capacity_log: 2,
        }),
    }
}

fn placement(ported: &[bool]) -> BigintPlacement {
    BigintPlacement {
        counts: [0; 10],
        classes: (ported.iter().enumerate())
            .map(|(ordinal, &ported)| class(ordinal, ported))
            .collect(),
    }
}

fn proof(memory: Option<u128>, deltas: &[u128]) -> BigintBridgeProof {
    BigintBridgeProof {
        exit: F128::from_raw(EXIT),
        port_exit: PortExit {
            memory: memory.map(F128::from_raw),
            deltas: deltas.iter().copied().map(F128::from_raw).collect(),
        },
        cycle: BigintCycleValues {
            pushed: Vec::new(),
            inc: None,
            lane: F128::default(),
            owned_tag: None,
            coverage: Vec::new(),
        },
        indicators: Vec::new(),
    }
}

// keep: (c) c_trace is the characteristic-two sum of c_gather and every sent part
#[test]
fn c_trace_is_c_gather_plus_memory_plus_deltas() {
    let gather = 0x5a5a_0000_ffff_1234_8765_0000_1111_2222;
    let ported = proof(Some(MEMORY), &DELTAS);
    assert_eq!(
        ported.port_exit.trace(F128::from_raw(gather)),
        F128::from_raw(gather ^ MEMORY ^ DELTAS[0] ^ DELTAS[1])
    );
    assert_eq!(
        proof(None, &[]).port_exit.trace(F128::from_raw(gather)),
        F128::from_raw(gather)
    );
}

// keep: (d) a placement without port tiles reads and writes no port exit field
#[test]
fn admitted_bridge_proofs_send_no_port_exit_fields() {
    let admitted = placement(&[false, false]).ported().count();
    assert_eq!(field_count(admitted), 0);
    assert!(proof(None, &[]).port_exit.check(admitted).is_ok());
    assert!(proof(Some(MEMORY), &[]).port_exit.check(admitted).is_err());
    assert_eq!(proof(None, &[]).port_exit.port_exit_fields(), []);
    let mut bytes = Vec::new();
    write_values(&mut bytes, &[F128::from_raw(EXIT)]);
    let mut input = Reader::new(&bytes);
    assert_eq!(
        read_exit(admitted, |count| input.values(count)).unwrap(),
        PortExit::default()
    );
    assert_eq!(input.values(1).unwrap(), [F128::from_raw(EXIT)]);

    let mixed = placement(&[true, false, true]).ported().count();
    assert_eq!(field_count(mixed), 3);
    let sent = proof(Some(MEMORY), &DELTAS);
    assert!(sent.port_exit.check(mixed).is_ok());
    assert!(proof(Some(MEMORY), &DELTAS[..1])
        .port_exit
        .check(mixed)
        .is_err());
    let mut bytes = Vec::new();
    write_values(&mut bytes, &sent.port_exit.port_exit_fields());
    let exit = read_exit(mixed, |count| Reader::new(&bytes).values(count)).unwrap();
    assert_eq!(exit, sent.port_exit);
}

/// Zero round polynomials for `schedule`, with nonces ground on a fixture
/// transcript that absorbs `fields` after the exit round.
fn ground_rounds(schedule: &PrefixExit, fields: &[F128], label: &[u8]) -> Vec<u8> {
    let mut prover = recorded_fixture(label);
    let mut bytes = Vec::new();
    for (round, &degree) in schedule.degrees().iter().enumerate() {
        if round == schedule.exit() {
            write_values(&mut bytes, fields);
            for field in fields {
                prover.append(field);
            }
        }
        let coefficients = vec![F128::default(); degree];
        write_values(&mut bytes, &coefficients);
        append_scheduled_round(&mut prover, &coefficients);
        let mut pow_nonces = Vec::new();
        grind_round::<F128, _>(degree, round, &mut pow_nonces, &mut prover).unwrap();
        bytes.extend(pow_nonces.into_iter().flat_map(u64::to_le_bytes));
        let _: F128 = prover.challenge().unwrap();
    }
    bytes
}

/// Two classes' virtual words: per record and lane, the pre-call word and
/// the increment (zero on a read-only lane).
const WORDS: [[[(u64, u64); 2]; 2]; 2] = [
    [
        [(0x11, 0x3), (0x2_0000, 0)],
        [(u64::MAX, 0x8000_0000_0000_0001), (0x5a, 0x1)],
    ],
    [
        [(0xdead_beef, 0xff00), (1, 1)],
        [(0, 0x77), (0x8000_0000_0000_0000, 0)],
    ],
];

// keep: (c) c_mem lands in memory.read and c_trace cancels a post-call gather, both as literal record and lane sums
#[test]
fn prefix_parts_match_literal_record_and_lane_sums() {
    let r_bit: Vec<_> = (0..6).map(|k| F128::from_raw(0x51ed_0000 + k)).collect();
    let weights = equality_table(&[F128::from_raw(0x2545), F128::from_raw(0x4f6c)]).unwrap();
    let (mut memory, mut post) = (F128::default(), F128::default());
    let mut deltas = [F128::default(); 2];
    for (class, records) in WORDS.iter().enumerate() {
        for (record, lanes) in records.iter().enumerate() {
            for (lane, &(old, delta)) in lanes.iter().enumerate() {
                let weight = weights[lane + 2 * record];
                memory += weight * lift(old, &r_bit).unwrap();
                deltas[class] += weight * lift(delta, &r_bit).unwrap();
                post += weight * lift(old ^ delta, &r_bit).unwrap();
            }
        }
    }
    let native = F128::from_raw(0x0bad_cafe);
    let sent = BigintBridgeProof {
        port_exit: PortExit {
            memory: Some(memory),
            deltas: deltas.to_vec(),
        },
        ..proof(None, &[])
    };
    assert_eq!(sent.port_exit.trace(post + native), native);
    assert_ne!(sent.port_exit.trace(post), post);

    let mut read = RamReadPorts::new(RamPortPlan::default());
    read.memory = Some(RamMemoryRead {
        fold: F128::from_raw(0x9e37),
        target: memory,
        words: Vec::new(),
    });
    assert_eq!(read.targets(), F128::from_raw(0x9e37) * memory);
}

// keep: (d) after the prefix rounds the transcript absorbs c_native, then c_mem, then each c_{Δ,c} in class order
#[test]
fn exit_fields_absorb_native_then_memory_then_class_deltas() {
    let schedule = PrefixExit::new(9, 2, &[&[2; 6]]).unwrap();
    let sent = proof(Some(MEMORY), &DELTAS);
    let fields = sent.port_exit.port_exit_fields();
    let mut native = vec![sent.exit];
    native.extend_from_slice(&fields);
    let rounds = ground_rounds(&schedule, &native, b"bigint-prefix-exit");
    let mut channel = Channel {
        stream: Stream::new(&rounds, 0),
        transcript: recorded_fixture(b"bigint-prefix-exit"),
    };
    let reduced = channel.reduce_prefix(
        "router.slots",
        &schedule,
        F128::default(),
        sent.port_exit.deltas.len(),
    );
    let events = channel.transcript.events();
    let expected = [EXIT, MEMORY, DELTAS[0], DELTAS[1]]
        .map(|value| TranscriptEvent::Absorb(F128::from_raw(value).encode().as_ref().to_vec()));
    let at = (events.windows(expected.len()))
        .position(|window| window == expected)
        .expect("c_native, c_mem and both increments in order");
    let drawn = (events[..at].iter())
        .filter(|event| matches!(event, TranscriptEvent::Challenges(_)))
        .count();
    assert_eq!(drawn, schedule.exit());
    assert!(matches!(events[at - 1], TranscriptEvent::Challenges(_)));
    let reduced = reduced.unwrap();
    assert_eq!(reduced.exit, sent.exit);
    assert_eq!(reduced.port_exit, sent.port_exit);
    channel.stream.finish().unwrap();
}

// keep: (c) the inverse class's padded-slot constant equals a literal sum over its dummy's set bits, low bit included
#[test]
fn dummy_scalar_matches_a_literal_sum_with_the_inverse_low_bit() {
    let inverse = IntegerClass::Secp256k1InvMod;
    let mut counts = [0; IntegerClass::COUNT];
    counts[inverse as usize] = 4;
    let mut bigint: BigintCounts = Default::default();
    bigint[1] = 4;
    let planned = Layout::of_counts(&counts).unwrap().unwrap();
    let mut layout =
        IntegerLayout::from_bigint_plan(&Default::default(), &bigint, &planned).unwrap();
    bigint[1] = 3;
    layout
        .bind_bigint_counts(&Default::default(), &bigint)
        .unwrap();
    let mut blocks = layout.bigint_blocks();
    let (Some((class, block)), None) = (blocks.next(), blocks.next()) else {
        panic!("one inverse block")
    };
    assert!(class.flavour().is_inverse());
    let dummy = class.dummy();
    assert_eq!(dummy.logical_words()[0] & 1, 1);

    let row_log = 6;
    let levels =
        Levels::checked(layout.log_bits() as u8, &[row_log], &BitzVersion::DEFAULT).unwrap();
    let rows: Vec<_> = (1..=1u128 << row_log)
        .map(|k| F128::from_raw(k * 0x1_0001))
        .collect();
    let columns: Vec<_> = (0..layout.log_bits() - row_log as usize)
        .map(|k| F128::from_raw(0x9e37 + k as u128))
        .collect();
    let column_weights = equality_table(&columns).unwrap();
    let claim = BitClaim {
        kind: ClaimKind::LeftLeaf,
        level: 0,
        terms: vec![TensorTerm {
            table: 0,
            rows: rows.clone(),
            columns,
        }],
        value: F128::default(),
    };
    let compiled = compile(&layout, &levels, &[claim]).unwrap();

    let mut expected = F128::default();
    let mut low_bits = F128::default();
    for rectangle in layout.rectangles() {
        for slot in block.records as usize..1 << block.log_capacity {
            for local in 0..1u32 << rectangle.log_width {
                let bit = rectangle.first_bit + local;
                let word = dummy.logical_words().get((bit / 64) as usize).copied();
                if word.is_some_and(|word| word >> (bit % 64) & 1 == 1) {
                    let position =
                        rectangle.offset as usize + (slot << rectangle.log_width) + local as usize;
                    let weight =
                        rows[position % rows.len()] * column_weights[position / rows.len()];
                    expected += weight;
                    if bit == 0 {
                        low_bits += weight;
                    }
                }
            }
        }
    }
    assert_ne!(low_bits, F128::default());
    assert_eq!(compiled.claims()[0].constant(), expected);
}
