use super::{
    admitted, completion, duplex, native, read, words, Calls, Fixture, KeccakPartition,
    KeccakPartitionExt, Plan, EMPTY_CORNERS,
};
use crate::keccak_gkr::resident::{
    graph::{bjk_graph_destroy, bjk_graph_drain, bjk_graph_submit, check},
    tests::device::joint::Recording,
    Binding, Phase,
};
use crate::keccak_gkr::split::tests::CASES;
use crate::keccak_gkr::{cuda::CudaRuntime, early::Input, CudaDriver, Driver};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use std::{ffi::c_void, ptr};
mod scatter;

// SAFETY: the fixture uses a repr(C) binding and an opaque executable.
// Successful end transfers ownership to the caller through the final drain.
unsafe extern "C" {
    pub(super) fn bjk_fixture_begin(
        stream: u64,
        b: *const Binding,
        invalid: u32,
        out: *mut *mut c_void,
    ) -> i32;
}

/// # Safety
/// Own the stream and captured allocations until the graph drains.
pub(super) unsafe fn capture(stream: u64, binding: Binding, invalid: bool) -> Recording {
    let mut raw = ptr::null_mut();
    // SAFETY: the caller owns the stream, binding and captured storage through drain.
    unsafe {
        assert_eq!(
            bjk_fixture_begin(stream, &raw const binding, invalid.into(), &raw mut raw),
            0
        );
        Recording::new(raw, stream, binding)
    }
}

fn wire(slots: [u8; 2], counts: [usize; 2], invalid: bool) {
    let mut d = CudaDriver::open(0).unwrap();
    let mut calls = std::array::from_fn(|p| Calls::new(p, counts[p]));
    if invalid {
        calls[0].payload[KeccakPartition::Short.old_words()] ^= 0b1;
    }
    let f = Fixture::new(&mut d, slots, calls);
    run(d.stream(), &mut d, f, None, invalid.then_some(106));
}

fn replay(case: [Option<usize>; 2]) {
    let (slots, counts) = super::wire_case(case);
    wire(slots, counts, false);
}

// keep: (d) Replay single-partition proofs with either corner absent.
#[test]
#[ignore = "native CUDA suite"]
fn single_bounded() {
    replay(CASES[0]);
    replay(CASES[1]);
}

// keep: (b) Reject a previous revision's completion on the same invocation.
#[test]
#[ignore = "native CUDA suite"]
fn revision_bounded() {
    replay(CASES[2]);
}

// keep: (b) Replay a shorter prefix in the original captured allocation.
#[test]
#[ignore = "native CUDA suite"]
fn shorter_bounded() {
    replay(CASES[3]);
}

// keep: (d) Check the compact gap with the larger Sponge partition.
#[test]
#[ignore = "native CUDA suite"]
fn sponge_bounded() {
    replay(CASES[4]);
}

// keep: (d) Check the compact gap with the larger Short partition.
#[test]
#[ignore = "native CUDA suite"]
fn short_bounded() {
    replay(CASES[5]);
}

// keep: (d) A placed empty corner still contributes to the transcript.
#[test]
#[ignore = "native CUDA suite"]
fn empty_corner_bounded() {
    for counts in EMPTY_CORNERS {
        wire([10, 10], counts, false);
    }
}

// keep: (e) A corrupt history must fail the captured completion.
#[test]
#[ignore = "native CUDA suite"]
fn corrupt_bounded() {
    wire([10, 10], [3, 2], true);
}

// keep: (d) Replay both admitted hash suites and program modes through scatter.
#[test]
#[ignore = "native CUDA suite"]
fn admitted_bounded() {
    for case in admitted::cases() {
        drop(scatter::exercise(case, false, None));
    }
}

// keep: (b) Retain stale reservations across failure, retry and population changes.
#[test]
#[ignore = "native CUDA suite"]
fn retry_bounded() {
    let mut previous = None;
    for (i, live) in [[2, 2], [2, 2], [1, 0], [0, 1]].into_iter().enumerate() {
        let case = admitted::subset([10, 10], live);
        previous = Some(scatter::exercise(case, i == 0, previous));
    }
}

// keep: (d) Authenticate empty scatter for each nonempty placement mask.
#[test]
#[ignore = "native CUDA suite"]
fn empty_scatter_bounded() {
    for slots in [[10, 0], [0, 10], [10, 10]] {
        let empty = admitted::subset(slots, [0, 0]);
        drop(scatter::exercise(empty, false, None));
    }
}

fn run(
    stream: u64,
    d: &mut CudaDriver<CudaRuntime>,
    mut f: Fixture,
    mut admitted: Option<[BinaryJoltTranscript; 3]>,
    error: Option<u32>,
) {
    let invalid = error.is_some();
    let setup = d.stream();
    let other_bits = d.alloc(6 * 16).unwrap();
    let (driver, inputs) = f.early(d, Some(setup));
    d.synchronize().unwrap();
    let mut chain = f.chain();
    // SAFETY: the fixture holds the stream, tables and callbacks through drain.
    let (mut submission, raw) = unsafe {
        let recording = capture(stream, chain.native.binding, invalid);
        let _records = chain.project(stream).unwrap();
        chain.place(stream).unwrap();
        while chain.phase() != Phase::Finished {
            chain.record_next(stream).unwrap();
        }
        let pending = chain.split(f.writer(stream)).unwrap();
        let routed = chain.register(pending).unwrap();
        let hosted = f.hosted(&routed, driver.context(0), inputs).unwrap();
        let token = hosted.enqueue().unwrap();
        let mut other = driver.context(0);
        other.r_bit = other_bits;
        assert!(f.hosted(&routed, other, inputs).unwrap().enqueue().is_err());
        let raw = recording.finish();
        (chain.finish_recording(token).unwrap(), raw)
    };
    let wire = if invalid {
        0
    } else {
        f.plan.native.proof_bytes()
    };
    let mut receipt = vec![0; 4 + wire + Plan::completion_bytes()];
    let retry = f.history.counts == [1, 1] && admitted.is_none();
    let runs = if admitted.is_some() || invalid {
        1
    } else if retry {
        3
    } else {
        2
    };
    let mut previous = Vec::new();
    for replay in 0..runs {
        if replay == 1 {
            f.plan.identity.proof += 1;
            f.plan.identity.generation += 1;
            f.plan.identity.history_token += 1;
            d.upload(f.history.completion, &words(&completion(f.plan.identity)))
                .unwrap();
            assert!(f
                .plan
                .bind(&f.allocation, f.history.clone(), f.headers, None)
                .is_err());
            f.plan.identity.layout_generation += 1;
            f.history.identity = f.plan.identity;
            assert!(submission.route(&f.chain(), f.writer(stream)).is_err());
            f.plan.identity.layout_generation -= 1;
            f.history.identity = f.plan.identity;
            if f.history.counts == [511, 1] {
                f.calls[0] = Calls::new(0, 510);
                f.history.counts[0] = 510;
                d.upload(f.history.fault, &super::ranked_counts(f.history.counts))
                    .unwrap();
                let (_, next) = f.early(d, Some(setup));
                let short = read(d, next[0], size_of::<Input>());
                d.upload(inputs[0], &short).unwrap();
            }
        }
        let current = f.chain();
        d.upload(f.history.invocation, &current.invocation().unwrap().bytes())
            .unwrap();
        d.upload(f.inputs[0], &duplex(&f.start)).unwrap();
        d.synchronize().unwrap();
        let w = f.writer(stream);
        let route = submission.route(&current, w).unwrap();
        let mut vector = w;
        vector.vector += 1;
        let mut nonce = w;
        nonce.nonce += 1;
        for writer in [vector, nonce] {
            assert!(submission.route(&current, writer).is_err());
        }
        let context = driver.context(0);
        let hosted = f.hosted(&route, context, inputs).unwrap();
        let mut foreign = context;
        foreign.r_bit = other_bits;
        let substitute = f.hosted(&route, foreign, inputs).unwrap();
        // SAFETY: this ticket owns the idle executable and the input uploads
        // are ordered on its stream. Drain checks the exact receipt length.
        unsafe {
            assert!(submission
                .submit(&current, &substitute, |_| unreachable!())
                .is_err());
            submission
                .submit(&current, &hosted, |s| {
                    check("joint GKR replay", bjk_graph_submit(s, raw))
                })
                .unwrap();
            assert_eq!(
                bjk_graph_drain(stream, raw, receipt.as_mut_ptr(), receipt.len() as u64),
                0
            );
        }
        let status = u32::from_le_bytes(receipt[..4].try_into().unwrap());
        let (proof, progress) = receipt[4..].split_at(wire);
        if replay == 2 {
            // Same proof, invocation slot and Z replay. Only the revision changed.
            assert_eq!(status, 0);
            assert_ne!(previous, progress);
            assert!(submission.complete(Ok((status, &previous))).is_err());
            assert!(submission.completed(&current).is_err());
            assert!(f.allocation.check(f.plan.lease_generation).is_err());
            break;
        }
        if retry && replay == 1 {
            previous = progress.to_vec();
        }
        let result = submission.complete(Ok((status, progress)));
        if let Some(expected) = error {
            assert_eq!(status, expected);
            assert!(result.is_err() && submission.completed(&current).is_err());
            break;
        }
        result.unwrap();
        let routed = submission.completed(&current).unwrap();
        f.check(
            d,
            &routed,
            proof,
            admitted
                .take()
                .unwrap_or_else(|| std::array::from_fn(|_| native())),
            (&driver, inputs),
        );
        driver.check(d, f.parts().len(), f.rounds());
    }
    // SAFETY: joint_end returned this graph once and the last replay drained.
    unsafe { bjk_graph_destroy(raw) };
}
