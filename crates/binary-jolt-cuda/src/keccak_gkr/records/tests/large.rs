//! Explicit-input device fixture. Its setup and full-record comparisons run
//! outside the captured proof, before the GKR timing fixture reserves its arena.
#![expect(
    clippy::unwrap_used,
    reason = "the native matrix supplies valid exponents and exclusive allocations"
)]

use super::super::{
    AllocationSet, History, Identity, KeccakGkrBackend, Layout, Records, ShardPlan, Source, Writer,
};
use super::{completion, device::capture, duplex, native, read, verify, words, Plan, ID};
use crate::device::schedule::ram::ports::history::KeccakPartitionExt;
use crate::keccak_gkr::resident::Phase;
use crate::keccak_gkr::{field_bytes, CudaDriver, Driver};
use binary_jolt_arith::{keccak::KeccakPartition, records::KeccakRecord};
use binary_jolt_isa::PortCall;
use binary_jolt_verifier::bitz::bridge::weights::prefix_mass;
use jolt_field::F128;

// SAFETY: large.cuh copies the repr(C) descriptor by value, using device
// addresses for the four samples and the comparison result.
unsafe extern "C" {
    fn bjk_large_records(
        stream: u64,
        records: *const Records,
        oracle: u64,
        status: u64,
        error: u64,
    ) -> i32;
}

struct Sample {
    history: Vec<u64>,
    checkpoint: [u64; 25],
    output: [u64; 25],
}

const SLOTS: usize = 1 << 18;

fn sample(i: usize, previous: Option<&Sample>) -> Sample {
    let part = KeccakPartition::ALL[i / 2];
    let flavour = part.flavours()[i % 2];
    let mut history = vec![0; part.stride()];
    let words = PortCall::Keccak(flavour)
        .ports()
        .map(|p| p.words)
        .sum::<usize>();
    let (port, abi) = part.writer().unwrap();
    let (writer, delta) = part.offsets(flavour, port, 0).unwrap();
    let len = abi.words;
    for (k, word) in history[..words].iter_mut().enumerate() {
        *word = ((i * 73 + k + 1) as u64).wrapping_mul(0x37ed_9b97_5d6a_a845);
    }
    if let Some(prior) = previous {
        history[writer..writer + len].copy_from_slice(&prior.output[..len]);
    }
    let input = KeccakRecord::input(flavour, |port, lane| {
        part.offsets(flavour, port, lane)
            .map(|(old, _)| history[old])
    })
    .unwrap();
    let (checkpoint, output) = KeccakRecord::permutation(input);
    let delta = delta.unwrap();
    for k in 0..len {
        history[delta + k] = history[writer + k] ^ output[k];
    }
    Sample {
        history,
        checkpoint: checkpoint[..25].try_into().unwrap(),
        output: output[..25].try_into().unwrap(),
    }
}

fn check(driver: &mut dyn Driver, ptr: u64, expected: &[u8]) {
    assert_eq!(read(driver, ptr, expected.len()), expected);
}

fn compare(
    driver: &mut dyn Driver,
    record: &Records,
    point: &[F128],
    lanes: u64,
    samples: &[Sample],
) {
    let low = record.bits[0].max(record.bits[1]) as usize;
    let one = F128::from_raw(1);
    let mut evaluations = Vec::new();
    for (p, &bits) in record.bits.iter().enumerate() {
        if bits == 0 {
            continue;
        }
        let k = bits as usize;
        let count = record.live[p] as usize;
        let flags = |end: usize| {
            [
                (one + point[0]) * prefix_mass(&point[1..k], end.div_ceil(2)).unwrap(),
                point[0] * prefix_mass(&point[1..k], end / 2).unwrap(),
            ]
        };
        let extension = prefix_mass(&point[k..low], 1).unwrap();
        let mut lanes: [F128; 25] =
            std::array::from_fn(|j| F128::from_raw(KeccakRecord::DEAD_OUTPUT[j].into()));
        let mut previous = [F128::default(); 2];
        for wave in 0..count.div_ceil(SLOTS) {
            let next = flags(count.min((wave + 1) * SLOTS));
            for (f, (&after, &before)) in next.iter().zip(&previous).enumerate() {
                let weight = extension * (after + before);
                let sample = &samples[4 * wave + 2 * p + f];
                for (j, value) in lanes.iter_mut().enumerate() {
                    let delta = sample.output[j] ^ KeccakRecord::DEAD_OUTPUT[j];
                    *value += weight * F128::from_raw(delta.into());
                }
            }
            previous = next;
        }
        evaluations.extend(lanes);
        evaluations.extend(previous);
    }
    check(driver, record.evaluations, &field_bytes(&evaluations));
    let mut joint = evaluations[..25].to_vec();
    if point.len() > low {
        for (value, &other) in joint.iter_mut().zip(&evaluations[27..]) {
            *value += point[low] * (*value + other);
        }
    }
    check(driver, lanes, &field_bytes(&joint));
}

pub(crate) fn exercise(n: usize, counts: [Option<usize>; 2]) {
    let mut driver = CudaDriver::open(0).unwrap();
    let stream = driver.stream();
    let identity = Identity {
        statement: [0x36; 32],
        generation: 1,
        layout_generation: 1,
        ..ID
    };
    let layout = Layout::new(8, 25, 0).unwrap();
    let (mut slots, live) = super::wire_case(counts);
    let largest = usize::from(slots[1] > slots[0]);
    slots[largest] = (n + usize::from(slots.contains(&0))) as u8;
    let shards = ShardPlan::new(slots, live).unwrap();
    let plan = KeccakGkrBackend::records(identity, &layout, shards, 0, false)
        .unwrap()
        .unwrap();
    let regions = plan
        .native()
        .region_bytes()
        .map(|size| driver.alloc(size).unwrap());
    driver
        .upload(regions[4], plan.native().constants())
        .unwrap();
    let inputs = [208, 16 * n, 400].map(|size| driver.alloc(size).unwrap());
    let transcript = native();
    driver.upload(inputs[0], &duplex(&transcript)).unwrap();
    // SAFETY: this driver acquired every region and owns it exclusively through all comparisons.
    let allocation = unsafe { AllocationSet::claim(1, regions, inputs) };
    let source = std::array::from_fn(|p| Source {
        ranked: driver.alloc((live[p] * 16).max(16)).unwrap(),
        history: driver
            .alloc((live[p] * KeccakPartition::ALL[p].stride() * size_of::<u64>()).max(8))
            .unwrap(),
    });
    let counts = live.map(|l| l as u32);
    let fault = super::upload(&mut driver, &super::ranked_counts(counts));
    let invocation = super::upload(&mut driver, &identity.invocation(counts, 2).bytes());
    let done = super::upload(&mut driver, &words(&completion(identity)));
    let history = History::fixture(
        identity,
        source,
        counts,
        0,
        26,
        25,
        (fault, invocation, done),
    );
    let headers = driver.alloc(plan.header_bytes().max(8)).unwrap();
    let mut chain = plan.bind(&allocation, history, headers, None).unwrap();
    let mut samples = Vec::new();
    for wave in 0..live[0].max(live[1]).div_ceil(SLOTS) {
        for i in 0..4 {
            let prior = wave.checked_sub(1).map(|prev| &samples[4 * prev + i]);
            samples.push(sample(i, prior));
        }
    }
    let image: Vec<_> = samples
        .iter()
        .flat_map(|s| s.history.iter().chain(&s.checkpoint))
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let oracle = super::upload(&mut driver, &image);
    let error = super::upload(&mut driver, &[0; 4]);
    let status = chain.status();
    // SAFETY: every directory, oracle and writable history region stays live on this stream.
    let setup = unsafe { bjk_large_records(stream, &raw const chain.records, oracle, status, 0) };
    assert_eq!(setup, 0);
    // SAFETY: the capture owns the stream, oracle, initialized sources and destination ranges.
    let (mut graph, routed) = unsafe {
        let recording = capture(stream, chain.native.binding, false);
        let r = chain.project(stream).unwrap();
        assert_eq!(
            bjk_large_records(stream, &raw const r, oracle, status, error),
            0
        );
        while chain.phase() != Phase::Finished {
            chain.record_next(stream).unwrap();
        }
        let pending = chain
            .split(Writer {
                identity,
                stream,
                duplex: inputs[0],
                vector: 21,
                nonce: 12,
            })
            .unwrap();
        let routed = chain.register(pending).unwrap();
        assert_eq!(
            bjk_large_records(stream, &raw const r, oracle, status, error),
            0
        );
        (
            chain.native.adopt_graph(recording.finish()).unwrap(),
            routed,
        )
    };
    let mut receipt = vec![0; 4 + plan.native().proof_bytes() + Plan::completion_bytes()];
    // SAFETY: the large prefix fixture captures only through registration.
    // The entire arena and oracle are live and exclusive until drain.
    unsafe { graph.submit(identity.generation, plan.native()) }.unwrap();
    graph.drain(identity.generation, &mut receipt).unwrap();
    let routed = plan
        .bind(&allocation, routed.history, headers, None)
        .unwrap()
        .route(routed.writer, false);
    check(&mut driver, status, &[0; 4]);
    check(&mut driver, error, &[0; 4]);
    let wire = read(
        &mut driver,
        regions[4] + plan.native().outputs()[2].start,
        plan.native().proof_bytes(),
    );
    assert_eq!(wire, receipt[4..4 + wire.len()]);
    let (proof, _) = verify::verify_route(&mut driver, &routed, transcript, &wire, None);
    let joint = verify::native(&routed, None, &proof, native());
    check(&mut driver, inputs[1], &field_bytes(joint.instance()));
    compare(
        &mut driver,
        routed.records().unwrap(),
        joint.instance(),
        inputs[2],
        &samples,
    );
}
