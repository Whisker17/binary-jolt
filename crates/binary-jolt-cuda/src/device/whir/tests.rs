//! Host-model tests of the folded WHIR commit: a byte-addressed model of the
//! planned arena runs each kernel's definition and logs every host transfer.
#![expect(
    clippy::unwrap_used,
    reason = "fixtures use admitted shapes and checked proofs"
)]

#[cfg(not(feature = "cuda"))]
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
#[cfg(not(feature = "cuda"))]
use std::time::Duration;

use binary_jolt_pcs::backend::{CheckedCommitShape, PcsExecutionError};
use binary_jolt_pcs::commit::commit_with_plan;
use binary_jolt_pcs::ntt::Encoder;
use binary_jolt_pcs::open::open;
use binary_jolt_pcs::opening_search::GrindSite;
use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry, BitsOpening};
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::transcript::{recorded_fixture, PreparedTranscript};
use binary_jolt_verifier::whir::code::DomainTable;
use binary_jolt_verifier::whir::error::WhirPhase;
#[cfg(not(feature = "cuda"))]
use binary_jolt_verifier::whir::fold::FoldForm;
use binary_jolt_verifier::whir::merkle::{hash_leaf, hash_node, Digest};
use binary_jolt_verifier::whir::params::{ParameterSet, Schedule, TraceOpening};
use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::F128;
use keccak::Keccak;

use super::grind::grind_reply;
use super::stream::QueryQueue;
use super::WhirReadbackOracle;
use super::{
    commit_claimed_on, commit_claimed_on_with, commit_on, element, grind_on, ArenaLaunch,
    ClaimedRows, FoldedWhirError, FoldedWhirOracle, Span, WhirArena, WhirStream, WhirWorkspace,
    LANES, LEAF_BYTES, LOW_BITS, OOD_SAMPLES,
};
use crate::device::budget::fits_regenerating;
use crate::device::encoding::limbs;
use crate::device::launch::blocks_for;
use crate::device::{fits, ArenaPlan, GpuError, OpError, Refusal, Shape};
#[cfg(not(feature = "cuda"))]
use crate::{device::ExpandCapacity, CudaBackend};

mod auxiliary;
mod fold;
mod join;
mod levels;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Upload,
    Download,
    Zero,
    Launch(&'static str),
}

/// The planned arena as host words, with every transfer and launch in order,
/// and the suite of the last leaf launch, which its parent bands must share.
pub(super) struct Model {
    memory: Mutex<Vec<u64>>,
    log: Mutex<Vec<(Kind, u64, u64)>>,
    suite: Mutex<Option<HashSuite>>,
    query_waits: Mutex<Vec<usize>>,
}

impl Model {
    pub(super) fn new(plan: &ArenaPlan) -> Arc<Self> {
        Arc::new(Self {
            memory: Mutex::new(vec![0; plan.bytes() as usize / 8]),
            log: Mutex::new(Vec::new()),
            suite: Mutex::new(None),
            query_waits: Mutex::new(Vec::new()),
        })
    }

    fn words(&self, offset: u64, len: u64) -> Vec<u64> {
        let at = offset as usize / 8;
        self.memory.lock().unwrap()[at..at + len as usize].to_vec()
    }

    fn write(&self, offset: u64, words: &[u64]) {
        let at = offset as usize / 8;
        self.memory.lock().unwrap()[at..at + words.len()].copy_from_slice(words);
    }

    fn values(&self, offset: u64, len: u64) -> Vec<F128> {
        let words = self.words(offset, 2 * len);
        words
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| element(pair))
            .collect()
    }

    fn put(&self, offset: u64, values: &[F128]) {
        let words: Vec<u64> = values.iter().flat_map(|&value| limbs(value)).collect();
        self.write(offset, &words);
    }

    /// Transfers of `kind` that touch `span`, after the first `from` log entries.
    fn touching(&self, kind: Kind, span: Span, from: usize) -> Vec<u64> {
        let log = self.log.lock().unwrap();
        log[from..]
            .iter()
            .filter(|&&(entry, offset, bytes)| {
                entry == kind && offset < span.end() && span.offset < offset + bytes
            })
            .map(|&(_, _, bytes)| bytes)
            .collect()
    }

    #[cfg(not(feature = "cuda"))]
    pub(super) fn assert_fold(&self, rows: Span, form: FoldForm) {
        assert_eq!(self.touching(Kind::Download, rows, 0), [] as [u64; 0]);
        let kernel = match form {
            FoldForm::Scalar => "binary_jolt_launch_whir_dense_fold",
            FoldForm::Affine => "binary_jolt_launch_whir_affine_fold",
        };
        assert_eq!(
            levels::count(&self.log.lock().unwrap(), kernel),
            1,
            "{kernel}"
        );
    }

    fn launches(&self) -> usize {
        let log = self.log.lock().unwrap();
        log.iter()
            .filter(|entry| matches!(entry.0, Kind::Launch(_)))
            .count()
    }
}

impl WhirStream for Model {
    fn defer_download(
        &self,
        queue: &mut QueryQueue,
        _: WhirReadbackOracle,
        reads: [(u64, usize); 2],
    ) -> Result<Option<usize>, GpuError> {
        let [(leaf, a), (digest, b)] = reads;
        let mut words = vec![0; a + b];
        let (leaves, digests) = words.split_at_mut(a);
        self.download_many(&mut [(leaf, leaves), (digest, digests)])?;
        let index = queue.modeled.len();
        queue.modeled.push(words);
        Ok(Some(index))
    }

    fn collect_downloads(&self, queue: &QueryQueue) -> Result<Vec<Vec<u64>>, GpuError> {
        if !queue.modeled.is_empty() {
            self.query_waits.lock().unwrap().push(queue.modeled.len());
        }
        Ok(queue.modeled.clone())
    }

    fn upload(&self, offset: u64, words: &[u64]) -> Result<(), GpuError> {
        let bytes = size_of_val(words) as u64;
        self.log.lock().unwrap().push((Kind::Upload, offset, bytes));
        self.write(offset, words);
        Ok(())
    }

    fn download(&self, offset: u64, words: &mut [u64]) -> Result<(), GpuError> {
        let bytes = size_of_val(words) as u64;
        self.log
            .lock()
            .unwrap()
            .push((Kind::Download, offset, bytes));
        words.copy_from_slice(&self.words(offset, words.len() as u64));
        Ok(())
    }

    fn zero(&self, offset: u64, bytes: u64) -> Result<(), GpuError> {
        self.log.lock().unwrap().push((Kind::Zero, offset, bytes));
        self.write(offset, &vec![0; bytes as usize / 8]);
        Ok(())
    }

    fn launch(&self, launch: &ArenaLaunch) -> Result<(), GpuError> {
        self.log
            .lock()
            .unwrap()
            .push((Kind::Launch(launch.name()), 0, 0));
        self.run(*launch);
        Ok(())
    }
}

mod model;

fn commit_shape(log_rows: usize, suite: HashSuite) -> CheckedCommitShape {
    let geometry = BitsGeometry { log_rows };
    CheckedCommitShape::trace(geometry, ParameterSet::default(), TraceOpening::Public)
        .unwrap()
        .with_hash_suite(suite)
}

fn admitted(log_t: u32, sheets: u32, log_rows: usize) -> (ArenaPlan, CheckedCommitShape) {
    admitted_with(log_t, sheets, log_rows, HashSuite::Sha3_256)
}

fn admitted_with(
    log_t: u32,
    sheets: u32,
    log_rows: usize,
    suite: HashSuite,
) -> (ArenaPlan, CheckedCommitShape) {
    let commit = commit_shape(log_rows, suite);
    let mut shape = Shape::new(log_t, sheets, Vec::new());
    shape.commit(&commit).unwrap();
    (fits(&shape).unwrap(), commit)
}

/// Rows from a fixed splitmix sequence.
fn rows(log_rows: usize) -> Arc<[[u64; 4]]> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ log_rows as u64;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb) ^ (z >> 31)
    };
    (0..1 << log_rows)
        .map(|_| [next(), next(), next(), next()])
        .collect()
}

/// Column `k` at `point`: the eq-weighted sum of bit `k` of every row.
fn columns(rows: &[[u64; 4]], point: &[F128]) -> Vec<F128> {
    let mut columns = vec![F128::from_raw(0); 256];
    for (r, row) in rows.iter().enumerate() {
        let eq = point
            .iter()
            .enumerate()
            .fold(F128::from_raw(1), |eq, (i, &p)| {
                eq * if r >> i & 1 == 1 {
                    p
                } else {
                    p + F128::from_raw(1)
                }
            });
        for (bit, column) in columns.iter_mut().enumerate() {
            if row[bit / 64] >> (bit % 64) & 1 == 1 {
                *column += eq;
            }
        }
    }
    columns
}

fn proof_bytes(geometry: BitsGeometry, proof: &WhirOpeningProof) -> Vec<u8> {
    let schedule = Schedule::public_trace(geometry, ParameterSet::default()).unwrap();
    let mut bytes = Vec::new();
    proof.write_for_schedule(&mut bytes, &schedule).unwrap();
    bytes
}

/// One opening of fixed rows, with the CPU prover's commitment and proof bytes.
struct Case {
    suite: HashSuite,
    geometry: BitsGeometry,
    rows: Arc<[[u64; 4]]>,
    row_point: Vec<F128>,
    column_point: [F128; 8],
    columns: Vec<F128>,
    commitment: WhirCommitment,
    proof: Vec<u8>,
}

impl Case {
    fn new(log_rows: usize) -> Self {
        Self::with_suite(log_rows, HashSuite::Sha3_256)
    }

    fn with_suite(log_rows: usize, suite: HashSuite) -> Self {
        let rows = rows(log_rows);
        let row_point: Vec<F128> = (0..log_rows as u128)
            .map(|i| F128::from_raw(0x1234 + i))
            .collect();
        let columns = columns(&rows, &row_point);
        let (geometry, column_point) = (BitsGeometry { log_rows }, [F128::from_raw(0x5678); 8]);
        let mut cpu = recorded_fixture(b"folded-whir");
        let plan = commit_shape(log_rows, suite).plan().clone();
        let (commitment, state) = commit_with_plan(plan, &rows, &mut cpu).unwrap();
        let opening = BitsOpening {
            geometry,
            row_point: &row_point,
            column_point: &column_point,
            columns: &columns,
        };
        let proof = proof_bytes(geometry, &open(state, &opening, &mut cpu).unwrap());
        Self {
            suite,
            geometry,
            rows,
            row_point,
            column_point,
            columns,
            commitment,
            proof,
        }
    }

    fn opening(&self) -> BitsOpening<'_> {
        BitsOpening {
            geometry: self.geometry,
            row_point: &self.row_point,
            column_point: &self.column_point,
            columns: &self.columns,
        }
    }

    /// Opens a folded commit, compares the CPU bytes and verifies the proof.
    fn check<T: PreparedTranscript>(
        &self,
        commitment: &WhirCommitment,
        oracle: FoldedWhirOracle,
        transcript: &mut T,
    ) {
        assert_eq!(*commitment, self.commitment);
        let proof = oracle.open(&self.opening(), transcript).unwrap();
        assert_eq!(
            proof_bytes(self.geometry, &proof),
            self.proof,
            "{:?}",
            self.geometry
        );
        let mut verifier = recorded_fixture(b"folded-whir");
        let public = TraceOpening::Public;
        let verified = WhirBits::verify_commit(
            &(),
            self.suite,
            self.geometry,
            public,
            commitment,
            &mut verifier,
        )
        .unwrap();
        WhirBits::verify_opening(&(), verified, &self.opening(), &proof, &mut verifier).unwrap();
    }
}

// keep: (d) opening after the codeword dies preserves both hash suites' proof bytes and folds the resident rows without reading them back
#[test]
fn folded_commit_releases_codeword_and_opens_like_cpu() {
    let shapes = [(7, 1, 7), (10, 4, 12), (11, 4, 13)];
    for (suite, (log_t, sheets, log_rows)) in [HashSuite::Sha3_256, HashSuite::Keccak256]
        .into_iter()
        .flat_map(|suite| shapes.map(|shape| (suite, shape)))
    {
        let shape = commit_shape(log_rows, suite);
        let mut device_shape = Shape::new(log_t, sheets, Vec::new());
        device_shape.commit(&shape).unwrap();
        let plan = fits_regenerating(&device_shape).unwrap();
        let arena = WhirArena::new(&plan, &shape).unwrap();
        assert!(!arena.retain_codeword);
        let model = Model::new(&plan);
        let case = Case::with_suite(log_rows, suite);
        model.write(arena.rows.offset, case.rows.as_flattened());
        let mut transcript = recorded_fixture(b"folded-whir");
        let workspace = Arc::<WhirWorkspace>::default();
        let resident = workspace.resident_rows(case.rows.len());
        let samples = shape.plan().commit_samples();
        let (commitment, oracle) = commit_on(
            model.clone(),
            &plan,
            &workspace,
            resident,
            shape,
            &mut transcript,
        )
        .unwrap();
        let sampled = Kind::Launch("binary_jolt_launch_whir_sample_answers");
        let log = model.log.lock().unwrap().clone();
        let launched = log.iter().filter(|entry| entry.0 == sampled).count();
        // Set 1 is Johnson, with samples, at level 0 from log rows 12 on.
        let johnson = log_rows >= 12;
        assert_eq!((samples > 0, launched), (johnson, usize::from(johnson)));
        for kind in [Kind::Upload, Kind::Download, Kind::Zero] {
            assert_eq!(model.touching(kind, arena.rows, 0), [0_u64; 0], "{kind:?}");
        }
        // The codeword region is dead after COMMIT: poison it before opening.
        let poison = vec![0xa5a5_a5a5_a5a5_a5a5; arena.codeword.bytes as usize / 8];
        model.write(arena.codeword.offset, &poison);
        case.check(&commitment, oracle, &mut transcript);

        let committed = log.len();
        let rows_read = model.touching(Kind::Download, arena.rows, committed);
        assert_eq!(rows_read, [] as [u64; 0], "{suite:?} {log_rows}");
        for kind in [Kind::Upload, Kind::Zero] {
            assert_eq!(model.touching(kind, arena.rows, 0), [0_u64; 0], "{kind:?}");
        }
        let bridge = Kind::Launch("binary_jolt_launch_whir_bridge_weight");
        let opened = model.log.lock().unwrap()[committed..].to_vec();
        let bridged = opened.iter().filter(|entry| entry.0 == bridge).count();
        assert_eq!(bridged, 1);
        let groups = model.touching(Kind::Download, arena.groups, committed);
        assert_eq!(groups.len(), 1);
        assert!(groups[0] <= arena.groups.bytes && groups[0].is_multiple_of(LEAF_BYTES));
    }
}

// keep: (d) retaining codeword bytes across Johnson commit samples preserves the proof and avoids regenerating leaves
#[test]
fn retained_trace_codeword_opens_like_cpu() {
    let log_rows = 12;
    let (plan, shape) = admitted(log_rows as u32, 1, log_rows);
    let arena = WhirArena::new(&plan, &shape).unwrap();
    assert!(arena.retain_codeword && shape.plan().commit_samples() > 0);
    let model = Model::new(&plan);
    let case = Case::new(log_rows);
    model.write(arena.rows.offset, case.rows.as_flattened());
    let mut transcript = recorded_fixture(b"folded-whir");
    let workspace = Arc::<WhirWorkspace>::default();
    let (commitment, oracle) = commit_on(
        model.clone(),
        &plan,
        &workspace,
        workspace.resident_rows(case.rows.len()),
        shape,
        &mut transcript,
    )
    .unwrap();
    let committed = model.log.lock().unwrap().len();
    case.check(&commitment, oracle, &mut transcript);
    let log = model.log.lock().unwrap();
    let opened = &log[committed..];
    let launches = |name| {
        opened
            .iter()
            .filter(|entry| entry.0 == Kind::Launch(name))
            .count()
    };
    assert_eq!(launches("binary_jolt_launch_whir_oracle_gather"), 1);
    assert_eq!(launches("binary_jolt_launch_whir_digest_gather"), 0);
    assert_eq!(launches("binary_jolt_launch_whir_regenerate"), 0);
}

// keep: (d) the arena grind returns the canonical least positions nonce from one launch and a 24-byte readback
#[test]
fn arena_grind_finds_the_least_positions_nonce() {
    let (plan, shape) = admitted(7, 1, 7);
    let arena = WhirArena::new(&plan, &shape).unwrap();
    let model = Model::new(&plan);
    for bits in [1, 4, 9, 13] {
        let label = format!("folded-whir-grind-{bits}");
        let snapshot = recorded_fixture(label.as_bytes()).prepare_pow().unwrap();
        let bits = GrindBits::new(bits).unwrap();
        let site = GrindSite {
            phase: WhirPhase::Positions,
            level: 0,
            round: 0,
            bits,
        };
        let before = model.log.lock().unwrap().len();
        let nonce = grind_on(&*model, &arena, site, &snapshot).unwrap();
        let expected = snapshot.search(u32::from(bits.get())).unwrap();
        assert_eq!(nonce.map(u64::from), expected, "{bits:?}");
        let log = model.log.lock().unwrap()[before..].to_vec();
        let kinds: Vec<Kind> = log.iter().map(|entry| entry.0).collect();
        assert_eq!(
            kinds,
            [
                Kind::Upload,
                Kind::Launch("binary_jolt_launch_whir_grind"),
                Kind::Download,
            ]
        );
        assert_eq!(log[0].2, 224);
        assert_eq!(log[2].2, 24);
        assert!(log
            .iter()
            .all(|&(_, offset, bytes)| bytes == 0 || arena.open_grind.holds(offset, bytes)));
    }
}

// keep: (d) the device must return the CPU's first hit even when warps race across claims
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: requires CUDA"]
fn device_opening_grind_returns_least_nonce() {
    use super::ArenaStream;
    use crate::device::Device;

    let (plan, shape) = admitted(7, 1, 7);
    let device = Device::with_plan(0, plan).unwrap();
    let arena = WhirArena::new(device.plan(), &shape).unwrap();
    let stream = ArenaStream(device.begin().unwrap());
    let snapshot = recorded_fixture(b"opening-grind").prepare_pow().unwrap();
    for bits in [8, 9, 11, 12, 13, 14, 15, 20] {
        let site = GrindSite {
            phase: WhirPhase::Positions,
            level: 0,
            round: 0,
            bits: GrindBits::new(bits).unwrap(),
        };
        let expected = snapshot.search(bits).unwrap();
        let actual = grind_on(&stream, &arena, site, &snapshot).unwrap();
        assert_eq!(actual.map(u64::from), expected, "{bits} bits");
    }
}

// keep: (e) a grind reply that skips a nonce below its hit, overruns its claims or misses without checking the range is refused
#[test]
fn inconsistent_grind_replies_are_refused() {
    let (end, blocks) = (1 << 11, 8);
    assert_eq!(grind_reply(end, blocks, [41, 40, 41]), Ok(Some(40)));
    assert_eq!(grind_reply(end, blocks, [end, end, end]), Ok(None));
    let exhausted_cursor = end + 8 * 8 * 256;
    assert_eq!(
        grind_reply(end, blocks, [exhausted_cursor, end, end]),
        Ok(None)
    );
    for reply in [
        [41, 40, 40],
        [39, 40, 41],
        [end, end, end - 1],
        [end, end + 1, end],
        [exhausted_cursor + 1, 40, 41],
        [41, 40, end + 1],
    ] {
        assert_eq!(
            grind_reply(end, blocks, reply),
            Err(FoldedWhirError::GrindReply),
            "{reply:?}"
        );
    }
}

// keep: (c) a partial query group spanning both cosets and repeated upper rows equals the direct sum
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: requires CUDA"]
fn device_regeneration_matches_direct_sum() {
    use super::ArenaStream;
    use crate::device::Device;

    let commit = commit_shape(16, HashSuite::Sha3_256);
    let mut shape = Shape::new(14, 4, Vec::new());
    shape.commit(&commit).unwrap();
    let device = Device::with_plan(0, fits_regenerating(&shape).unwrap()).unwrap();
    let arena = WhirArena::new(device.plan(), &commit).unwrap();
    let stream = ArenaStream(device.begin().unwrap());
    let c = arena.layout.logs().0;
    let half = 1_u64 << c;
    let positions: Vec<_> = (0..16)
        .chain(half - 1..half + 15)
        .chain([2 * half - 1])
        .collect();
    stream
        .upload(arena.rows.offset, rows(16).as_flattened())
        .unwrap();
    stream
        .upload(arena.open_steps.offset, &arena.steps)
        .unwrap();
    stream
        .upload(arena.open_indices.offset, &positions)
        .unwrap();
    let regenerate = |tables| {
        let leaves = arena.groups.offset;
        let launch = ArenaLaunch::Regenerate {
            message: arena.rows.offset,
            tables,
            steps: arena.open_steps.offset,
            positions: arena.open_indices.offset,
            leaves,
            domain: 2 * half,
            log_positions: c,
            queries: positions.len() as u32,
            slabs: 1,
        };
        arena.admit(&[launch]).unwrap();
        stream
            .zero(leaves, LEAF_BYTES * positions.len() as u64)
            .unwrap();
        stream.launch(&launch).unwrap();
        let mut words = vec![0; positions.len() * 2 * LANES];
        stream.download(leaves, &mut words).unwrap();
        words
    };
    let tables = arena.banks.tables;
    assert_eq!(regenerate(tables), regenerate(Span { bytes: 0, ..tables }));
}

// keep: (a) on a device, the folded commit and the opening with its device level-0 fold match the CPU prover byte for byte under both hash suites
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_folded_commit_opens_like_cpu() {
    use crate::native_suite::extent;
    for &(log_t, sheets, log_rows) in &[(10, 4, 12), (11, 4, 13), (14, 4, 16)][extent(0, 2)..] {
        device_trace_open_matches_cpu(log_t, sheets, log_rows, false);
    }
}

// keep: (d) compact bridge samples and retained codeword gathers preserve the trace proof bytes under both hash suites
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_retained_trace_codeword_opens_like_cpu() {
    device_trace_open_matches_cpu(14, 4, 16, true);
}

#[cfg(feature = "cuda")]
fn device_trace_open_matches_cpu(log_t: u32, sheets: u32, log_rows: usize, retained: bool) {
    use super::{commit, ArenaStream};
    use crate::device::Device;
    use crate::native_suite::extent;

    for &suite in &[HashSuite::Sha3_256, HashSuite::Keccak256][..extent(2, 1)] {
        let commit_shape = commit_shape(log_rows, suite);
        let mut shape = Shape::new(log_t, sheets, Vec::new());
        shape.commit(&commit_shape).unwrap();
        let plan = if retained {
            fits(&shape)
        } else {
            fits_regenerating(&shape)
        }
        .unwrap();
        let device = Device::with_plan(0, plan).unwrap();
        let ctx = device.begin().unwrap();
        let arena = WhirArena::new(device.plan(), &commit_shape).unwrap();
        assert_eq!(arena.retain_codeword, retained);
        let case = Case::with_suite(log_rows, suite);
        let rows = ArenaStream(ctx.clone());
        rows.upload(arena.rows.offset, case.rows.as_flattened())
            .unwrap();
        let mut transcript = recorded_fixture(b"folded-whir");
        let resident = ctx.resident_rows(case.rows.len());
        let (commitment, oracle) = commit(&ctx, resident, commit_shape, &mut transcript).unwrap();
        case.check(&commitment, oracle, &mut transcript);
    }
}

// keep: (e) a folded oracle opened directly, on a plan whose opening groups alias the expanded trace, waits for the trace's reader before its first write and releases the trace, as a new claim does; opening it retires its claim
#[cfg(not(feature = "cuda"))]
#[test]
fn a_direct_opening_waits_for_the_trace_reader_and_releases_the_trace() {
    let (_, commit_shape) = admitted(10, 1, 10);
    let mut shape = Shape::new(10, 1, Vec::new());
    shape.commit(&commit_shape).unwrap();
    shape
        .expand(ExpandCapacity::for_trace(10, false, 64))
        .unwrap();
    let plan = fits(&shape).unwrap();
    let arena = WhirArena::new(&plan, &commit_shape).unwrap();
    let backend = CudaBackend::emulated(&shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let workspace = session.context().whir_workspace();
    let model = Model::new(&plan);
    let case = Case::new(10);
    model.write(arena.rows.offset, case.rows.as_flattened());
    let mut transcript = recorded_fixture(b"folded-whir");
    let rows = ClaimedRows::claim(workspace, case.rows.len()).unwrap();
    let share = rows.share();
    let (commitment, oracle) = commit_claimed_on(
        model.clone(),
        &plan,
        workspace,
        rows,
        commit_shape,
        &mut transcript,
    )
    .unwrap();

    let (start, end) = session.publish_leased_trace().unwrap();
    assert!(arena.groups.offset < end && start < arena.groups.end());
    assert!(!share.retired());
    let committed = model.log.lock().unwrap().len();
    // The oracle is not `Send`, so it opens here and the reader runs beside it.
    std::thread::scope(|scope| {
        let (entered, reading) = mpsc::channel();
        let (finished, opened) = mpsc::channel();
        let (session, model) = (&session, &model);
        let reader = scope.spawn(move || {
            session.with_expanded_trace(|_| {
                entered.send(()).unwrap();
                // An opening that ignored this reader would finish well
                // within the timeout.
                let waiting = opened.recv_timeout(Duration::from_secs(2));
                (waiting, model.log.lock().unwrap().len())
            })
        });
        reading.recv().unwrap();
        case.check(&commitment, oracle, &mut transcript);
        let _ = finished.send(());
        let seen = reader.join().unwrap().unwrap();
        assert_eq!(seen, (Err(RecvTimeoutError::Timeout), committed));
    });
    assert!(model.log.lock().unwrap().len() > committed);
    assert!(session.with_expanded_trace(|_| ()).is_none());
    assert!(share.retired());

    // The next claim's commit may write over a trace, so it releases it too.
    drop(share);
    assert!(session.publish_leased_trace().is_some());
    let claimed = ClaimedRows::claim(workspace, case.rows.len()).unwrap();
    assert!(session.with_expanded_trace(|_| ()).is_none());
    drop(claimed);
}

// keep: (e) a plan whose WHIR regions or rows differ from the commit, or a launch argument outside its assigned region, is refused before any transfer or launch
#[test]
fn mismatched_shape_rows_or_bounds_are_refused_before_launch() {
    let (plan, shape) = admitted(7, 1, 7);
    let (other_plan, other_shape) = admitted(10, 4, 12);
    let bare = fits(&Shape::new(7, 1, Vec::new())).unwrap();
    let cases = [
        (&bare, shape.clone(), 128, "WHIR commit codeword"),
        (&plan, other_shape.clone(), 4096, "committed rows"),
        (&other_plan, shape.clone(), 128, "committed rows"),
    ];
    for (plan, shape, rows, name) in cases {
        let model = Model::new(plan);
        let mut transcript = recorded_fixture(b"folded-whir");
        let workspace = Arc::<WhirWorkspace>::default();
        let resident = workspace.resident_rows(rows);
        let refused = commit_on(
            model.clone(),
            plan,
            &workspace,
            resident,
            shape,
            &mut transcript,
        );
        assert!(
            matches!(refused, Err(PcsExecutionError::Backend(FoldedWhirError::Region { name: found, .. })) if found == name),
            "{name}"
        );
        assert!(model.log.lock().unwrap().is_empty());
    }
    let model = Model::new(&plan);
    let mut transcript = recorded_fixture(b"folded-whir");
    let workspace = Arc::<WhirWorkspace>::default();
    let resident = workspace.resident_rows(64);
    let refused = commit_on(
        model.clone(),
        &plan,
        &workspace,
        resident,
        shape.clone(),
        &mut transcript,
    );
    assert!(matches!(
        refused,
        Err(PcsExecutionError::Backend(FoldedWhirError::Rows {
            rows: 64,
            expected: 128
        }))
    ));
    assert_eq!(model.launches(), 0);

    let mut regenerating = Shape::new(10, 4, Vec::new());
    regenerating.commit(&other_shape).unwrap();
    let regenerating = fits_regenerating(&regenerating).unwrap();
    let mut arena = WhirArena::new(&regenerating, &other_shape).unwrap();
    let digests = |output| ArenaLaunch::Digests {
        nodes: arena.tree.offset,
        nodes_len: 31,
        indices: arena.open_indices.offset,
        indices_len: 1,
        output,
        first: 0,
        count: 2,
        blocks: 1,
    };
    // Use the last leaf of the original allocation to back the spill.
    let spill = arena.groups.end() - 2 * LEAF_BYTES;
    arena.groups.bytes -= LEAF_BYTES;
    assert!(arena.groups.holds(spill, LEAF_BYTES));
    let regenerate = ArenaLaunch::Regenerate {
        message: arena.rows.offset,
        tables: arena.banks.tables,
        steps: arena.open_steps.offset,
        positions: arena.open_indices.offset,
        leaves: spill,
        domain: 16,
        log_positions: 3,
        queries: 2,
        slabs: 1,
    };
    for (launch, outside) in [
        (
            digests(arena.open_digests.end() - 32),
            arena.open_digests.end() - 32,
        ),
        (digests(arena.rows.offset), arena.rows.offset),
        (regenerate, spill),
    ] {
        assert!(matches!(
            arena.admit(&[launch]),
            Err(FoldedWhirError::Outside { offset, .. }) if offset == outside
        ));
    }

    // A set-4 codeword at the target chunk exceeds the device budget.
    let set4 = CheckedCommitShape::trace(
        BitsGeometry { log_rows: 26 },
        ParameterSet::trace(4).unwrap(),
        TraceOpening::Public,
    )
    .unwrap();
    let mut shape = Shape::new(26, 1, Vec::new());
    shape.commit(&set4).unwrap();
    assert!(matches!(fits(&shape), Err(Refusal::Exceeds { .. })));
}

/// A stream whose every command faults.
struct Faulted;

impl WhirStream for Faulted {
    fn upload(&self, _: u64, _: &[u64]) -> Result<(), GpuError> {
        Err(OpError::Address.into())
    }

    fn download(&self, _: u64, _: &mut [u64]) -> Result<(), GpuError> {
        Err(OpError::Address.into())
    }

    fn zero(&self, _: u64, _: u64) -> Result<(), GpuError> {
        Err(OpError::Address.into())
    }

    fn launch(&self, _: &ArenaLaunch) -> Result<(), GpuError> {
        Err(OpError::Address.into())
    }
}

// keep: (e) another context's row handle, or a second commit while an oracle is outstanding, is refused before any transfer or launch; open, drop and a failed commit release the claim
#[test]
fn foreign_rows_and_a_second_commit_are_refused_before_launch() {
    let (plan, shape) = admitted(7, 1, 7);
    let arena = WhirArena::new(&plan, &shape).unwrap();
    let case = Case::new(7);
    // One workspace per proof context; a context's clones share it.
    let workspace = Arc::<WhirWorkspace>::default();
    let foreign = Arc::<WhirWorkspace>::default().resident_rows(case.rows.len());
    let commit = |stream: Arc<dyn WhirStream>, rows| {
        let mut transcript = recorded_fixture(b"folded-whir");
        let shape = shape.clone();
        commit_on(stream, &plan, &workspace, rows, shape, &mut transcript)
            .map(|(commitment, oracle)| (commitment, oracle, transcript))
    };
    let resident = || workspace.resident_rows(case.rows.len());
    let model = || {
        let model = Model::new(&plan);
        model.write(arena.rows.offset, case.rows.as_flattened());
        model
    };

    let refused = model();
    assert!(matches!(
        commit(refused.clone(), foreign),
        Err(PcsExecutionError::Backend(FoldedWhirError::Binding))
    ));
    assert!(refused.log.lock().unwrap().is_empty());

    assert!(matches!(
        commit(Arc::new(Faulted), resident()),
        Err(PcsExecutionError::Backend(FoldedWhirError::Gpu(_)))
    ));
    let first = commit(model(), resident()).unwrap();
    assert!(matches!(
        commit(refused.clone(), resident()),
        Err(PcsExecutionError::Backend(FoldedWhirError::Claimed))
    ));
    assert!(refused.log.lock().unwrap().is_empty());

    drop(first);
    let (commitment, oracle, mut transcript) = commit(model(), resident()).unwrap();
    case.check(&commitment, oracle, &mut transcript);
    assert!(commit(model(), resident()).is_ok());
}

// keep: (e) staged rows hold their workspace's claim into the oracle, which only that workspace accepts; another workspace's rows are refused before launch, and a refusal, open or drop releases the claim
#[test]
fn claimed_rows_carry_their_claim_into_the_oracle() {
    let (plan, shape) = admitted(7, 1, 7);
    let arena = WhirArena::new(&plan, &shape).unwrap();
    let case = Case::new(7);
    let (workspace, other) = (Arc::<WhirWorkspace>::default(), Arc::default());
    let staged = |workspace: &Arc<WhirWorkspace>, rows| ClaimedRows {
        rows,
        claim: Arc::new(workspace.claim().unwrap()),
    };
    let commit = |stream: Arc<dyn WhirStream>, rows| {
        let mut transcript = recorded_fixture(b"folded-whir");
        let shape = shape.clone();
        commit_claimed_on(stream, &plan, &workspace, rows, shape, &mut transcript)
            .map(|(commitment, oracle)| (commitment, oracle, transcript))
    };
    let model = || {
        let model = Model::new(&plan);
        model.write(arena.rows.offset, case.rows.as_flattened());
        model
    };
    let claimed =
        |workspace: &Arc<WhirWorkspace>| matches!(workspace.claim(), Err(FoldedWhirError::Claimed));

    let rows = staged(&workspace, case.rows.len());
    assert!(rows.belongs_to(&workspace) && !rows.belongs_to(&other));
    assert!(claimed(&workspace));
    drop(rows);
    assert!(!claimed(&workspace));

    let refused = model();
    assert!(matches!(
        commit(refused.clone(), staged(&other, case.rows.len())),
        Err(PcsExecutionError::Backend(FoldedWhirError::Binding))
    ));
    assert!(matches!(
        commit(refused.clone(), staged(&workspace, 64)),
        Err(PcsExecutionError::Backend(FoldedWhirError::Rows {
            rows: 64,
            expected: 128
        }))
    ));
    assert!(refused.log.lock().unwrap().is_empty());
    assert!(!claimed(&other) && !claimed(&workspace));

    let (commitment, oracle, mut transcript) =
        commit(model(), staged(&workspace, case.rows.len())).unwrap();
    assert!(oracle.belongs_to(&workspace) && !oracle.belongs_to(&other));
    assert!(claimed(&workspace));
    case.check(&commitment, oracle, &mut transcript);
    assert!(!claimed(&workspace));

    let live = commit(model(), staged(&workspace, case.rows.len())).unwrap();
    assert!(claimed(&workspace));
    drop(live);
    assert!(!claimed(&workspace));
}

// keep: (c) commit_claimed_on_with runs after_encode once between encode launch and root download, never on refusal
#[test]
fn commit_after_encode_runs_between_launch_and_download() {
    let (plan, shape) = admitted(7, 1, 7);
    let arena = WhirArena::new(&plan, &shape).unwrap();
    let case = Case::new(7);
    let workspace = Arc::<WhirWorkspace>::default();
    let model = Model::new(&plan);
    model.write(arena.rows.offset, case.rows.as_flattened());

    let mut refused_calls = 0;
    let mut refused_hook = || refused_calls += 1;
    let mut transcript = recorded_fixture(b"folded-whir");
    let bad = ClaimedRows::claim(&workspace, 64).unwrap();
    let refused = commit_claimed_on_with(
        model.clone(),
        &plan,
        &workspace,
        bad,
        shape.clone(),
        &mut transcript,
        Some(&mut refused_hook),
    );
    assert!(refused.is_err());
    assert_eq!(refused_calls, 0);

    let mut calls = 0;
    let mut saw_launch_before_download = false;
    let mut hook = || {
        calls += 1;
        let log = model.log.lock().unwrap();
        let has_launch = log.iter().any(|&(k, _, _)| matches!(k, Kind::Launch(_)));
        let has_download = log.iter().any(|&(k, _, _)| k == Kind::Download);
        saw_launch_before_download = has_launch && !has_download;
    };
    let rows = ClaimedRows::claim(&workspace, case.rows.len()).unwrap();
    let (commitment, oracle) = commit_claimed_on_with(
        model.clone(),
        &plan,
        &workspace,
        rows,
        shape,
        &mut transcript,
        Some(&mut hook),
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert!(saw_launch_before_download);
    let has_download = {
        let log = model.log.lock().unwrap();
        log.iter().any(|&(k, _, _)| k == Kind::Download)
    };
    assert!(has_download);
    case.check(&commitment, oracle, &mut transcript);
}
