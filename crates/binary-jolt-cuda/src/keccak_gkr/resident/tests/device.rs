pub(in crate::keccak_gkr) mod joint;
use crate::keccak_gkr::records::large;

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use jolt_field::F128;
use serde_json::json;

use super::super::{graph::Graph, BoundPlan, Phase};
use super::{field_bytes, KeccakGkrInputs, Lanes, Launch, WitnessLaunch};
use super::{native, shared, sponge, wire_suffixes, EndState, Fixture, KeccakGkrBackend, Shape};
use crate::device::compute_capability;
use crate::keccak_gkr::receipt::{Model, Pass, Timings};
use crate::keccak_gkr::CudaDriver;

// SAFETY: graph.cuh accepts a live stream and two device addresses for a 208-byte copy.
unsafe extern "C" {
    fn bjk_restore_duplex(stream: u64, dst: u64, src: u64) -> i32;
}

type Counts = [Option<usize>; 2];

fn fixture(n: usize, counts: Counts, zero: bool, ticks: u32) -> (Fixture, u64) {
    let driver = CudaDriver::open(0).unwrap();
    let stream = driver.stream();
    (
        Fixture::new(Box::new(driver), n, counts, zero, ticks),
        stream,
    )
}

fn bound(f: &Fixture, diagnostics: bool) -> BoundPlan<'_> {
    let mut plan = f
        .plan
        .bind(
            &f.allocation,
            f.allocation.generation(),
            (f.binding.ticked != 0).then_some(f.binding.common),
        )
        .unwrap();
    plan.binding.diagnostics = u32::from(diagnostics);
    plan.binding.fault = f.binding.fault;
    plan
}

fn capture(f: &Fixture, stream: u64, diagnostics: bool) -> Graph {
    bound(f, diagnostics).capture_graph(stream, true).unwrap()
}

fn run(f: &Fixture, g: &mut Graph, receipt: &mut [u8]) -> (u128, u128) {
    let generation = f.allocation.generation();
    let start = Instant::now();
    // SAFETY: the fixture owns the initialized regions on the capture stream through drain.
    unsafe { g.submit(generation, &f.plan) }.unwrap();
    let submit = start.elapsed().as_nanos();
    g.drain(generation, receipt).unwrap();
    (submit, start.elapsed().as_nanos())
}

fn execute(f: &mut Fixture, g: &mut Graph) {
    let mut receipt = vec![0; 4 + f.plan.proof_bytes()];
    let _elapsed = run(f, g, &mut receipt);
    let expected = f.oracle();
    let _encode_ns = f.compare(&receipt, &expected);
    f.check_state(&expected);
}

fn valid(n: usize, counts: Counts, zero: bool) {
    let (mut f, stream) = fixture(n, counts, zero, 0);
    if zero && n == 10 {
        let groups = f.binding.extent.groups;
        assert_eq!(groups.blocks, 2);
        assert_eq!(groups.stored, if counts[0] == Some(512) { 2 } else { 1 });
        assert!(f
            .witness
            .committed()
            .skip(32 << n)
            .take(25 << n)
            .any(|x| x != 0));
        assert!(f.output.lanes.iter().any(|x| *x != F128::from_raw(0)));
    }
    let mut graph = capture(&f, stream, false);
    execute(&mut f, &mut graph);
}

// keep: (d) Aliased staging, dead checkpoints and physical zero groups cover both walk directions.
#[test]
#[ignore = "native CUDA suite"]
fn resident_zero_bounded() {
    let shape = Shape::new(9, 12).unwrap();
    assert!(KeccakGkrBackend::resident_plan(shape, None, None, 0)
        .unwrap()
        .is_none());
    valid(9, [Some(0), None], true);
    valid(10, [None, Some(0)], true);
    valid(10, [Some(512), Some(512)], true);
}

// keep: (d) Exercise final partial words, a compact gap and both partition offsets.
#[test]
#[ignore = "native CUDA suite"]
fn resident_partial_bounded() {
    valid(9, [Some(1), None], false);
    valid(9, [None, Some(511)], false);
    valid(10, [Some(511), Some(1)], false);
}

// keep: (b) Swapping unequal partitions must invalidate the captured placement.
#[test]
#[ignore = "native CUDA suite"]
fn resident_placement_bounded() {
    let (mut f, stream) = fixture(11, [Some(513), Some(1)], false, 0);
    let mut first = capture(&f, stream, false);
    execute(&mut f, &mut first);
    let mut f = f.replace_placement([Some(1), Some(513)]);
    // SAFETY: the re-seeded arena still owns every range. The new placement must fail before launch.
    let stale = unsafe { first.submit(1, &f.plan) };
    assert!(stale.is_err());
    assert_eq!(f.allocation.geometry_mismatches(), 1);
    let mut second = capture(&f, stream, false);
    execute(&mut f, &mut second);
    assert_eq!(f.allocation.capture_misses(), 2);
}

// keep: (e) A short wire or exhausted draw must fail uniformly and poison the lease.
#[test]
#[ignore = "native CUDA suite"]
fn resident_failure_bounded() {
    // Request a status-only drain without forcing a filtered redraw.
    const SHORT_WIRE: u32 = 12;
    for suffix in wire_suffixes() {
        let (mut f, stream) = fixture(9, [Some(1), None], false, 0);
        let mut plan = bound(&f, false);
        plan.binding.fault = SHORT_WIRE;
        plan.binding.fields -= suffix;
        let limit = plan.binding.fields;
        let mut graph = plan.capture_graph(stream, true).unwrap();
        // SAFETY: the shortened wire and shifted nonces stay inside the
        // fixture's control allocation, which remains live until drain.
        unsafe { graph.submit(1, &f.plan) }.unwrap();
        let mut status = [0; 4];
        assert!(graph.drain(1, &mut status).is_err());
        assert_eq!(u32::from_le_bytes(status), 1);
        f.assert_wire_overflow(limit);
    }

    let (mut f, stream) = fixture(9, [Some(1), None], false, 0);
    let mut normal = capture(&f, stream, false);
    f.binding.fault = 4;
    let mut diagnostic = capture(&f, stream, true);
    // SAFETY: both graphs retain the same initialized fixture and live stream until drain.
    unsafe {
        assert!(diagnostic.submit(2, &f.plan).is_err());
        diagnostic.submit(1, &f.plan).unwrap();
        assert!(normal.submit(1, &f.plan).is_err());
    }
    let mut status = [0; 4];
    assert!(diagnostic.drain(1, &mut status).is_err());
    assert_eq!(u32::from_le_bytes(status), 5);
    // SAFETY: both handles remain live. The owner must reject either launch after the failed walk.
    unsafe {
        assert!(normal.submit(1, &f.plan).is_err());
        assert!(diagnostic.submit(1, &f.plan).is_err());
    }
    f.binding.fault = 0;
    let source = Lanes::new(KeccakGkrInputs::Witness(&f.witness)).unwrap();
    let d = &mut f.driver;
    let restore = |failed_stream| {
        assert_eq!(failed_stream, stream);
        d.upload(f.binding.control, f.plan.constants())?;
        source.upload(&mut **d, f.binding.extent.words)?;
        d.upload(
            f.binding.duplex,
            &sponge(&EndState::capture(&native()).unwrap()),
        )?;
        d.upload(f.binding.instance, &field_bytes(&f.output.instance))?;
        d.upload(f.binding.lanes, &field_bytes(&f.output.lanes))?;
        d.launch(&Launch::Witness(WitnessLaunch::new(
            f.binding.extent,
            source.counts,
        )))
    };
    // SAFETY: the driver retains the failed stream. Restore replaces all inputs
    // and rebuilds both sliced states on that stream before publishing generation 2.
    unsafe { f.allocation.recover(2, restore) }.unwrap();
    // SAFETY: the storage remains live but a stale handle may not claim the new generation.
    let stale = unsafe { normal.submit(2, &f.plan) };
    assert!(stale.is_err());
    let mut restored = capture(&f, stream, false);
    execute(&mut f, &mut restored);
}

// keep: (c) Both common suffix directions must produce the same member coefficients as the CPU.
#[test]
#[ignore = "native CUDA suite"]
fn resident_shared_bounded() {
    joint::exercise();
}

fn seed(f: &mut Fixture) -> u64 {
    let addr = f.driver.alloc(208).unwrap();
    f.driver
        .upload(addr, &sponge(&EndState::capture(&native()).unwrap()))
        .unwrap();
    f.driver.synchronize().unwrap();
    addr
}

fn reset(f: &Fixture, stream: u64, src: u64) {
    // SAFETY: both disjoint 208-byte buffers belong to this fixture and stream.
    let status = unsafe { bjk_restore_duplex(stream, f.binding.duplex, src) };
    assert_eq!(status, 0);
}

// keep: (b) Replaying without clearing W or scratch exposes stale XOR partials and cursor state.
#[test]
#[ignore = "native CUDA suite"]
fn resident_replay_bounded() {
    let (mut f, stream) = fixture(10, [Some(511), Some(1)], false, 0);
    let src = seed(&mut f);
    let mut graph = capture(&f, stream, false);
    let mut instrumented = capture(&f, stream, true);
    let shape = f.plan.geometry.shape;
    let model = Model::k1(shape, Some(511), Some(1)).unwrap();
    let len = 4 + f.plan.proof_bytes();
    let mut receipt = vec![0; len + f.plan.diagnostic_bytes()];
    let expected = f.oracle();
    for _ in 0..2 {
        reset(&f, stream, src);
        let _normal = run(&f, &mut graph, &mut receipt[..len]);
        let _encode_ns = f.compare(&receipt[..len], &expected);
        f.check_state(&expected);
        reset(&f, stream, src);
        let _measured = run(&f, &mut instrumented, &mut receipt);
        let _encode_ns = f.compare(&receipt[..len], &expected);
        f.check_state(&expected);
        let boundaries = instrumented.times().unwrap();
        let parsed = f
            .plan
            .diagnostics(&receipt[4..len], &receipt[len..])
            .unwrap();
        assert_eq!(parsed.trials, f.expected_trials(&receipt[..len], 8, 256));
        model
            .assert_ownership(Timings::from_drain(&boundaries, &parsed))
            .unwrap();
    }
    assert_eq!(f.allocation.capture_misses(), 2);
}

// keep: (a) Check both sides of the old cap and extreme imbalance in both orders.
#[test]
#[ignore = "native CUDA suite"]
fn resident_boundary_large() {
    large::exercise(9, [None, Some(512)]);
    large::exercise(10, [Some(513), None]);
    valid(9, [None, Some(512)], false);
    valid(10, [Some(513), None], false);
    for count in [(1 << 18) - 1, 1 << 18, (1 << 18) + 1] {
        large::exercise(if count > 1 << 18 { 19 } else { 18 }, [Some(count), None]);
        valid(
            if count > 1 << 18 { 19 } else { 18 },
            [Some(count), None],
            false,
        );
    }
    for counts in [[Some(1 << 19), Some(1)], [Some(1), Some(1 << 19)]] {
        large::exercise(20, counts);
        valid(20, counts, false);
    }
}

// keep: (a) Every sparse exponent retains the dense wrapper's zero suffix.
#[test]
#[ignore = "native CUDA suite"]
fn resident_sparse_large() {
    for n in 18..=24 {
        large::exercise(n, [Some(513), None]);
        valid(n, [Some(513), None], false);
    }
}

fn receipt_directory() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    if let Some(archive) = exe.ancestors().find(|dir| dir.ends_with("extracted-cuda")) {
        let config = archive.parent().unwrap().join("native-cuda-run.toml");
        return super::results_directory(&std::fs::read_to_string(config).unwrap()).unwrap();
    }
    std::env::var_os("BINARY_JOLT_K1_RECEIPTS")
        .map_or_else(|| PathBuf::from("target/native-results"), PathBuf::from)
}

fn qualify(case: &str, n: usize, counts: Counts) {
    let start = Instant::now();
    let (mut f, stream) = fixture(n, counts, false, 0);
    let src = seed(&mut f);
    let model = Model::k1(f.plan.geometry.shape, counts[0], counts[1]).unwrap();
    let preparation = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut normal = capture(&f, stream, false);
    let mut measured = capture(&f, stream, true);
    let capture_ns = start.elapsed().as_nanos();
    let enforce_timing = compute_capability(0).unwrap() == (12, 0);
    let head = std::env::var("GITHUB_SHA").unwrap_or_else(|_| {
        let rev = Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .unwrap();
        assert!(rev.status.success());
        String::from_utf8(rev.stdout).unwrap().trim().to_owned()
    });
    let dir = receipt_directory();
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("stage-timings.jsonl");
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .unwrap();
    let size = f.plan.diagnostic_bytes();
    let len = f.plan.proof_bytes();
    let mut normal_receipt = vec![0; 4 + len];
    let mut diagnostic_receipt = vec![0; 4 + len + size];
    let expected = f.oracle();
    for pass in 0..2 {
        reset(&f, stream, src);
        let (normal_submit, normal_ns) = run(&f, &mut normal, &mut normal_receipt);
        let nonce_encode_ns = f.compare(&normal_receipt, &expected);
        reset(&f, stream, src);
        let (diagnostic_submit, diagnostic_ns) = run(&f, &mut measured, &mut diagnostic_receipt);
        let (proof, diagnostics) = diagnostic_receipt.split_at(4 + len);
        let diagnostic_encode_ns = f.compare(proof, &expected);
        assert_eq!(proof, normal_receipt);
        if pass == 0 {
            f.check_state(&expected);
        }
        let boundaries = measured.times().unwrap();
        let parsed = f.plan.diagnostics(&proof[4..], diagnostics).unwrap();
        assert_eq!(parsed.trials, f.expected_trials(proof, 8, 256));
        let spans = Timings::from_drain(&boundaries, &parsed);
        model.assert_ownership(spans).unwrap();
        let suite = "LaneKeccak";
        let mut receipt = Vec::new();
        let passed = model
            .write_jsonl(
                &mut receipt,
                Pass {
                    head: &head,
                    suite,
                    case,
                    cut: 0,
                    generation: 1,
                    index: pass,
                    warm: pass != 0,
                },
                spans,
            )
            .unwrap();
        let wall = json!({"stage":"cuda.keccak.wall","head":head,"suite":suite,"case":case,"cut":0,
            "generation":1,"pass":pass,"warm":pass!=0,"preparation_ns":preparation,"capture_ns":capture_ns,
            "normal_nonce_encode_ns":nonce_encode_ns,"diagnostic_nonce_encode_ns":diagnostic_encode_ns,
            "capture_misses":if pass==0 {f.allocation.capture_misses()} else {0},
            "geometry_mismatches":f.allocation.geometry_mismatches(),
            "normal_ns":normal_ns,"normal_submit_ns":normal_submit,"diagnostic_ns":diagnostic_ns,
            "diagnostic_submit_ns":diagnostic_submit,"diagnostic_bytes":size,"status_bytes":4,
            "diagnostic_overhead_ns":diagnostic_ns as i128-normal_ns as i128,"proof_bytes":len,
            "h2d_bytes":0,"cold_command_bytes":f.plan.constants().len(),"submissions":1,"nodes":129});
        writeln!(&mut receipt, "{wall}").unwrap();
        file.write_all(&receipt).unwrap();
        // GKR warm limits are calibrated to sm_120 (RTX 5090); other architectures still
        // check proof parity, state, span ownership, and write stage-timings.jsonl above.
        if enforce_timing {
            assert!(
                passed,
                "Keccak GKR warm timing exceeded its group or subtotal limit"
            );
        }
    }
}

// keep: (a) Freeze the census and the balanced reference predictions before dispatch.
#[test]
#[ignore = "native CUDA suite"]
fn resident_reference_large() {
    large::exercise(17, [None, Some(105_856)]);
    large::exercise(18, [Some(1 << 17), Some(1 << 17)]);
    qualify("census", 17, [Some(105_856), None]);
    qualify("reference", 18, [Some(1 << 17), Some(1 << 17)]);
}

// keep: (a) Standalone dense stress cannot be replaced by a smaller admitted cut.
#[test]
#[ignore = "native CUDA suite"]
fn resident_dense_large() {
    large::exercise(24, [Some(1 << 23), Some(1 << 23)]);
    qualify("dense", 24, [Some(1 << 23), Some(1 << 23)]);
}
