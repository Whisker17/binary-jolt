#![expect(clippy::unwrap_used, reason = "bounded split and receipt fixtures")]

use super::{padding, Field, Operation, Receipt, Split};
use crate::keccak_gkr::{
    field_bytes,
    records::tests::{duplex, read, wire_case},
    resident::{
        tests::{native, split_fixture},
        CURSOR, STATE,
    },
    Driver, HostDriver,
};
use binary_jolt_arith::keccak::{KeccakNative, KeccakPartition};
use binary_jolt_verifier::{
    bitz::bridge::{
        ports::{OffsetGather, PortProvider},
        weights::OmegaTensor,
    },
    points::{equality_table, WordLift},
    stages::link::keccak::RoutedClaims,
};
use jolt_field::{One, Zero, F128};
use jolt_transcript::{FieldTranscript, Transcript};
use std::{collections::BTreeMap, slice};

fn field([lo, hi]: Field) -> F128 {
    F128::from_raw(u128::from(lo) | (u128::from(hi) << 64))
}

fn read_receipt(d: &mut dyn Driver, address: u64) -> Receipt {
    // SAFETY: Receipt consists solely of integers and has a checked C layout.
    let mut r: Receipt = unsafe { std::mem::zeroed() };
    // SAFETY: the exclusive byte view is used only for this synchronous download.
    let bytes = unsafe { slice::from_raw_parts_mut((&raw mut r).cast(), size_of::<Receipt>()) };
    d.download(address, bytes).unwrap();
    r
}

fn assert_unused_zero(r: &Receipt) {
    assert!(r.proof[r.fields as usize..].iter().all(|&x| x == [0, 0]));
    assert!(r.value[r.endpoints as usize..].iter().all(|&x| x == [0, 0]));
    for (p, row) in r.point.iter().enumerate() {
        let len = r.n as usize + if p == 2 { 11 } else { 12 };
        assert!(row[len..].iter().all(|&x| x == [0, 0]));
    }
    assert!(r.weight[r.weights as usize..]
        .iter()
        .all(|w| [w.provider, w.offset, w.endpoint, w.point] == [0; 4] && w.factor == [0, 0]));
    assert!(r.tensor[r.tensors as usize..]
        .iter()
        .all(|t| [t.provider, t.kind, t.point, t.bits] == [0; 4] && t.value == [0, 0]));
    assert!(r.coefficient[r.endpoints as usize..]
        .iter()
        .all(|&x| x == [0, 0]));
    assert!(r.scaled[r.weights as usize..].iter().all(|&x| x == [0, 0]));
}

pub(in crate::keccak_gkr) fn check_receipt(
    d: &mut dyn Driver,
    address: u64,
    claims: &mut RoutedClaims,
    transcript: &mut impl FieldTranscript<F128>,
) -> [OffsetGather; 2] {
    let r = read_receipt(d, address);
    assert_eq!(r.registered, 1);
    assert_unused_zero(&r);
    assert_eq!(r.endpoints as usize, claims.ram_endpoints().len());
    let mut terms = BTreeMap::<_, Vec<_>>::new();
    let mut j = 0;
    for (i, e) in claims.ram_endpoints().iter().enumerate() {
        assert_eq!(field(r.value[i]), e.value);
        for expected in &e.weights {
            let w = r.weight[j];
            let a = w.provider as usize;
            let k = r.bits[a] as usize;
            let point = r.point[w.point as usize].map(field);
            let end = r.n as usize + if w.point == 2 { 11 } else { 12 };
            let bits = point[end - 6..end].try_into().unwrap();
            let tensor = OmegaTensor::word_window(0, point[..k].to_vec(), bits).unwrap();
            let key = (
                PortProvider::Keccak(KeccakPartition::ALL[a]),
                w.offset as usize,
            );
            assert_eq!(w.endpoint as usize, i);
            assert_eq!(key, (expected.provider, expected.offset));
            let factor = field(w.factor);
            assert_eq!(
                expected.omega.table_tensors(),
                &[tensor.clone().scaled(factor)]
            );
            let scaled = field(r.scaled[j]);
            assert_eq!(scaled, factor * field(r.coefficient[i]));
            terms
                .entry((e.source, key))
                .or_default()
                .push(tensor.scaled(scaled));
            j += 1;
        }
    }
    assert_eq!(r.weights as usize, j);
    let gathers = claims.register_ram(transcript).unwrap();
    assert!(claims.ram_endpoints().is_empty());
    for gather in &gathers {
        for (provider, offset, omega) in gather.port_weights() {
            let key = (gather.source, (provider, offset));
            assert_eq!(terms.remove(&key).unwrap(), omega.table_tensors());
        }
    }
    assert!(terms.is_empty());
    gathers
}

// The records oracle checks the wire and registration. Also admit arbitrary
// 25-lane states here, independent of port encoding and RAM initialization.
fn check(driver: Box<dyn Driver>, stream: u64, counts: [Option<usize>; 2]) {
    let (slots, live) = wire_case(counts);
    let bits = slots.map(|s| u32::from(s.saturating_sub(1)));
    let n = usize::from(KeccakNative::from_slots(slots).unwrap().n());
    let (mut d, b, claims, witness) = split_fixture(driver, n, counts);
    let live = live.map(|c| c as u32);
    let job = Split {
        bits,
        live,
        headers: d.alloc(16 * (live[0] + live[1]).max(1) as usize).unwrap(),
        s12: b.rows[0],
        evaluations: d.alloc(54 * 16).unwrap(),
        receipt: b.control + (6 << 20),
        vector: 0,
        nonce: 0,
        expected: padding().unwrap().counts(bits),
    };
    let words = witness.committed().collect::<Vec<_>>();
    let mut cpu = native();
    let mut proof = Vec::new();
    let mut state = [F128::zero(); 134];
    for (i, o) in [claims.middle.unwrap(), claims.inputs, claims.output]
        .iter()
        .enumerate()
    {
        state[44 * i..44 * i + o.point.len()].copy_from_slice(&o.point);
        state[131 + i] = o.value;
        if i == 2 {
            continue;
        }
        let q = &o.point;
        let lift = WordLift::new(&q[n + 6..]).unwrap();
        let lanes = equality_table(&q[n..n + 5]).unwrap();
        let evaluate = |slot: usize, start: usize, k: usize| {
            equality_table(&q[..k])
                .unwrap()
                .into_iter()
                .enumerate()
                .map(|(r, w)| {
                    lanes
                        .iter()
                        .enumerate()
                        .map(|(lane, &a)| {
                            w * a * lift.evaluate(words[((slot + lane) << n) + start + r])
                        })
                        .sum::<F128>()
                })
                .sum::<F128>()
        };
        proof.push(evaluate(0, 0, n));
        for (corner, k) in bits.into_iter().filter(|&k| k != 0).enumerate() {
            proof.push(evaluate(32, corner << (bits[0].max(bits[1])), k as usize));
        }
    }
    if bits[0] != 0 {
        proof.extend([F128::zero(); 2]);
    }
    for v in &proof {
        cpu.append(v);
    }
    d.zero(job.headers, 16 * (live[0] + live[1]).max(1) as usize)
        .unwrap();
    d.zero(job.evaluations, 54 * 16).unwrap();
    d.upload(job.receipt, &vec![0x5a; size_of::<Receipt>()])
        .unwrap();
    d.zero(b.control + CURSOR, 4).unwrap();
    d.upload(b.control + STATE, &field_bytes(&state)).unwrap();
    let run = |d: &mut dyn Driver, op| {
        // SAFETY: the witness, control and split allocations remain live through download.
        unsafe { job.dispatch(&b, stream, op) }.unwrap();
        let mut status = [0; 4];
        d.download(b.control + CURSOR, &mut status).unwrap();
        u32::from_le_bytes(status)
    };
    assert_eq!(run(&mut *d, Operation::Split), 0);
    let wire = job.receipt + std::mem::offset_of!(Receipt, proof) as u64;
    assert_eq!(read(&mut *d, wire, proof.len() * 16), field_bytes(&proof));
    assert_eq!(read(&mut *d, b.duplex, 208), duplex(&cpu));
    assert_eq!(run(&mut *d, Operation::Register), 0);
    let receipt = read_receipt(&mut *d, job.receipt);
    assert_unused_zero(&receipt);
    assert_eq!(receipt.stamp, [0; 6]);
    assert_eq!(run(&mut *d, Operation::Register), 0x4b00_0031);
    for index in [131, 132] {
        d.zero(b.control + CURSOR, 4).unwrap();
        state[index] += F128::one();
        d.upload(b.control + STATE, &field_bytes(&state)).unwrap();
        assert_eq!(run(&mut *d, Operation::Split), 0x4b00_0001);
        state[index] += F128::one();
    }
}
pub(in crate::keccak_gkr) const CASES: [[Option<usize>; 2]; 6] = [
    [Some(0), None],
    [None, Some(1)],
    [Some(1), Some(1)],
    [Some(511), Some(1)],
    [Some(1), Some(513)],
    [Some(513), Some(1)],
];

// keep: (d) Match both native openings, verifier RAM registration and the final duplex.
#[test]
fn split_matches_verifier() {
    for counts in CASES {
        check(Box::<HostDriver>::default(), 0, counts);
    }
}

// keep: (d) Check native split openings, registration and corrupt terminals.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "native CUDA suite"]
fn split_bounded() {
    use crate::keccak_gkr::CudaDriver;
    for counts in CASES {
        let d = CudaDriver::open(0).unwrap();
        let stream = d.stream();
        check(Box::new(d), stream, counts);
    }
}
