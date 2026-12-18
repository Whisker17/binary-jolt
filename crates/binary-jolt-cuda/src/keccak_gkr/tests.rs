#![expect(clippy::unwrap_used, reason = "tests")]

use std::sync::{Arc, Mutex};

use binary_jolt_keccak::{
    prove, prove_with_backend, OutputClaim, PermutationStatement, ProverBackend, Shape, Witness,
};
use binary_jolt_keccak_gkr::TranscriptPolicy;
use binary_jolt_transcript::LaneKeccak;
use jolt_field::{One, Zero, F128};
use jolt_transcript::{prover_transcript, FieldTranscript, ProverState};

#[cfg(feature = "cuda")]
use super::cuda::CudaDriver;
use super::host::HostDriver;
use super::launch::{Address, Driver, Launch};
use super::layer::{eq_table, power_table, BITS, SKIP};
use super::{
    KeccakGkrBackend, KeccakGkrError, KeccakGkrInputs, Stage, FIELD_BYTES, MAX_ARENA_BYTES,
};

type Native = ProverState<LaneKeccak>;

fn native() -> Native {
    prover_transcript::<LaneKeccak>(&[0x36; 32], &[0x42u64; 4])
}

/// `count` deterministic nonzero input states.
fn inputs(count: u64) -> Vec<[u64; 25]> {
    (0..count)
        .map(|g| {
            std::array::from_fn(|lane| {
                (g.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (lane as u64 + 1)).rotate_left(lane as u32)
            })
        })
        .collect()
}

/// An instance point that mixes binary coordinates, whose equality factors multiply the field
/// unit by a constant, with values whose upper 64-bit limb is nonzero.
fn instance(n_log: usize) -> Vec<F128> {
    (0..n_log as u128)
        .map(|i| match i % 4 {
            1 => F128::one(),
            3 => F128::zero(),
            _ => F128::from_raw((0x9876 << 64) | (0x1234 + i)),
        })
        .collect()
}

fn policy() -> TranscriptPolicy {
    TranscriptPolicy {
        label_prefix: Some(7),
        field_prefix: Some(11),
        grind_bits: |_| 0,
    }
}

/// Proves `count` inputs through the wrapper with the CPU and with `backend`, and compares.
fn wrapper_parity(n_log: usize, count: u64, backend: impl Fn(&Witness) -> KeccakGkrBackend) {
    let shape = Shape::new(n_log, 12).unwrap();
    compare_wrapper(shape, &inputs(count), instance(n_log), backend);
}

fn compare_wrapper(
    shape: Shape,
    inputs: &[[u64; 25]],
    point: Vec<F128>,
    backend: impl FnOnce(&Witness) -> KeccakGkrBackend,
) {
    let witness = Witness::generate(shape, inputs).unwrap();
    let output = OutputClaim::of_inputs(shape, inputs, point).unwrap();
    let statement = PermutationStatement::new(shape, output).unwrap();
    let (mut cpu, mut gpu) = (native(), native());
    let (expected, expected_claims) = prove(&mut cpu, &statement, &witness).unwrap();
    let mut backend = backend(&witness);
    let (proof, claims) = prove_with_backend(&mut gpu, &statement, &mut backend).unwrap();
    assert_eq!(proof.messages, expected.messages);
    assert_eq!(proof.nonces, expected.nonces);
    assert_eq!(claims, expected_claims);
    let next: [F128; 2] = [gpu.challenge().unwrap(), cpu.challenge().unwrap()];
    assert_eq!(next[0], next[1]);
}

fn mixed_case(
    n_log: usize,
    driver: Box<dyn Driver>,
) -> (Vec<[u64; 25]>, Vec<F128>, KeccakGkrBackend) {
    let shape = Shape::new(n_log, 12).unwrap();
    let mut dense = inputs(258);
    let sponge = dense.pop().unwrap();
    let backend = KeccakGkrBackend::new(
        driver,
        KeccakGkrInputs::Partitions {
            shape,
            short: Some(&dense),
            sponge: Some(&[sponge]),
        },
    )
    .unwrap();
    assert_eq!(backend.geometry.extent.groups.stored, 3);
    dense.resize(shape.n() / 2, [0; 25]);
    dense.push(sponge);
    // A binary coordinate could give the lone Sponge input zero weight.
    let point = (0..n_log)
        .map(|i| F128::from_raw((0x9876 << 64) | (0x1234 + i as u128)))
        .collect();
    (dense, point, backend)
}

/// Runs the bare GKR reduction at `depth` with the CPU and with `backend`, and compares.
fn gkr_parity(
    n_log: usize,
    depth: usize,
    count: u64,
    backend: impl Fn(Shape, &[[u64; 25]]) -> KeccakGkrBackend,
) {
    let shape = Shape::new(n_log, depth).unwrap();
    let inputs = inputs(count);
    let witness = Witness::generate(shape, &inputs).unwrap();
    let output = OutputClaim::of_inputs(shape, &inputs, instance(n_log)).unwrap();
    let (mut cpu, mut gpu) = (native(), native());
    let expected = binary_jolt_keccak_gkr::prove(&mut cpu, &witness, &output, policy()).unwrap();
    let mut backend = backend(shape, &inputs);
    let (messages, claims, _) =
        binary_jolt_keccak_gkr::prove_with_backend(&mut gpu, &mut backend, &output, policy())
            .unwrap();
    assert_eq!(messages, expected.0, "depth {depth}, {count} inputs");
    assert_eq!(claims, expected.1);
}

fn host_witness(witness: &Witness) -> KeccakGkrBackend {
    KeccakGkrBackend::host(KeccakGkrInputs::Witness(witness)).unwrap()
}

fn host_inputs(shape: Shape, inputs: &[[u64; 25]]) -> KeccakGkrBackend {
    KeccakGkrBackend::host(KeccakGkrInputs::Permutations { shape, inputs }).unwrap()
}

/// Fault injection state: device calls made so far, the call that fails first, and the call
/// index of each layer endpoint download.
#[derive(Default)]
struct Faults {
    calls: usize,
    fail_at: usize,
    endpoints: Vec<usize>,
    allocations: Vec<usize>,
    walks: Vec<(u32, u32)>,
    fail_after_walk: bool,
    launches: usize,
    downloaded: usize,
}

/// The host driver, failing every device call from call `fail_at` on.
struct Faulty {
    host: HostDriver,
    faults: Arc<Mutex<Faults>>,
}

impl Faulty {
    fn spend(&self) -> Result<(), KeccakGkrError> {
        let mut faults = self.faults.lock().unwrap();
        if faults.calls >= faults.fail_at {
            return Err(KeccakGkrError::Driver {
                operation: "injected fault",
                status: 3,
            });
        }
        faults.calls += 1;
        Ok(())
    }
}

impl Driver for Faulty {
    fn alloc(&mut self, bytes: usize) -> Result<Address, KeccakGkrError> {
        self.faults.lock().unwrap().allocations.push(bytes);
        self.host.alloc(bytes)
    }

    fn free(&mut self, address: Address) -> Result<(), KeccakGkrError> {
        self.host.free(address)
    }

    fn upload(&mut self, dst: Address, bytes: &[u8]) -> Result<(), KeccakGkrError> {
        self.spend()?;
        self.host.upload(dst, bytes)
    }

    fn download(&mut self, src: Address, out: &mut [u8]) -> Result<(), KeccakGkrError> {
        if out.len() == BITS * FIELD_BYTES {
            let mut faults = self.faults.lock().unwrap();
            let call = faults.calls;
            faults.endpoints.push(call);
        }
        self.spend()?;
        self.faults.lock().unwrap().downloaded += out.len();
        self.host.download(src, out)
    }

    fn zero(&mut self, dst: Address, bytes: usize) -> Result<(), KeccakGkrError> {
        self.spend()?;
        self.host.zero(dst, bytes)
    }

    fn launch(&mut self, launch: &Launch) -> Result<(), KeccakGkrError> {
        // The stream check just before a walk injects its pre-dispatch failure.
        if !matches!(launch, Launch::Walk(_)) {
            self.spend()?;
        }
        self.host.launch(launch)?;
        let mut faults = self.faults.lock().unwrap();
        faults.launches += 1;
        if let Launch::Walk(walk) = launch {
            faults.walks.push((walk.from, walk.to));
            if std::mem::take(&mut faults.fail_after_walk) {
                return Err(KeccakGkrError::Driver {
                    operation: "after walk",
                    status: 3,
                });
            }
        }
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), KeccakGkrError> {
        self.spend()?;
        self.host.synchronize()
    }
}

/// A host backend over [`Faulty`], and the state that arms it.
fn faulty(shape: Shape, inputs: &[[u64; 25]]) -> (KeccakGkrBackend, Arc<Mutex<Faults>>) {
    let faults = Arc::new(Mutex::new(Faults {
        fail_at: usize::MAX,
        ..Faults::default()
    }));
    let driver = Faulty {
        host: HostDriver::default(),
        faults: Arc::clone(&faults),
    };
    let inputs = KeccakGkrInputs::Permutations { shape, inputs };
    (
        KeccakGkrBackend::new(Box::new(driver), inputs).unwrap(),
        faults,
    )
}

// keep: (a) the host build of the kernels matches the CPU wrapper proof byte for byte
#[test]
fn host_wrapper_matches_cpu() {
    wrapper_parity(9, 512, host_witness);
    wrapper_parity(10, 700, host_witness);
}

// keep: (b) all-zero shards store one padding block and still prove exactly
#[test]
fn host_wrapper_matches_cpu_on_dead_shard() {
    wrapper_parity(9, 0, host_witness);
    wrapper_parity(10, 1, host_witness);
}

// keep: (d) both corners, the gap and trailing padding contribute to one transcript
#[test]
fn host_mixed_partitions_match_cpu() {
    let (dense, point, backend) = mixed_case(11, Box::new(HostDriver::default()));
    compare_wrapper(backend.shape(), &dense, point, |_| backend);

    // A declared empty Short half is still the low corner. With one omitted
    // block the compact and logical tables have the same size but different order.
    let shape = Shape::new(10, 12).unwrap();
    let mut dense = vec![[0; 25]; 512];
    dense.extend(inputs(300));
    compare_wrapper(shape, &dense, instance(10), |_| {
        KeccakGkrBackend::host(KeccakGkrInputs::Partitions {
            shape,
            short: Some(&[]),
            sponge: Some(&dense[512..]),
        })
        .unwrap()
    });
}

// keep: (c) the two routing corners stay distinct even when they share a transpose block.
#[cfg_attr(feature = "cuda", ignore = "requires CUDA")]
#[test]
fn shared_output_lanes_match_padded_corners() {
    for log in [9, 11] {
        let shape = Shape::new(log, 12).unwrap();
        let low: Vec<_> = (0..log - 1)
            .map(|i| F128::from_raw(7 + i as u128))
            .collect();
        let mut dense = inputs(4);
        let second = dense.pop().unwrap();
        let (_, lanes) =
            KeccakGkrBackend::shared(0, shape, &[&dense, &[second]], &low, None).unwrap();
        dense.resize(shape.n() / 2, [0; 25]);
        dense.push(second);
        for (corner, value) in lanes.into_iter().enumerate() {
            let mut point = low.clone();
            point.push(F128::from_raw(corner as u128));
            assert_eq!(
                value,
                OutputClaim::of_inputs(shape, &dense, point).unwrap().lanes
            );
        }
    }
}

// keep: (d) a single transcript spans both sparse corners beyond the old shard limit
#[test]
fn host_joint_proof_above_log18() {
    let (dense, point, backend) = mixed_case(19, Box::new(HostDriver::default()));
    compare_wrapper(backend.shape(), &dense, point, |_| backend);
}

// keep: (a) the only declared partition starts at zero, even for Sponge
#[test]
fn host_single_partition_matches_cpu() {
    let shape = Shape::new(9, 12).unwrap();
    let states = inputs(300);
    for (short, sponge) in [
        (Some(states.as_slice()), None),
        (None, Some(states.as_slice())),
    ] {
        compare_wrapper(shape, &states, instance(9), |_| {
            KeccakGkrBackend::host(KeccakGkrInputs::Partitions {
                shape,
                short,
                sponge,
            })
            .unwrap()
        });
    }
}

// keep: (a) neither partition may overflow its corner or share a block with the other
#[test]
fn host_rejects_invalid_partitions() {
    let states = inputs(513);
    let large = Some(states.as_slice());
    let empty = Some(&states[..0]);
    for (n_log, short, sponge) in [
        (9, None, None),
        (9, empty, empty),
        (9, None, large),
        (10, large, empty),
        (10, empty, large),
    ] {
        let shape = Shape::new(n_log, 12).unwrap();
        assert!(KeccakGkrBackend::host(KeccakGkrInputs::Partitions {
            shape,
            short,
            sponge
        })
        .is_err());
    }
}

// keep: (c) every segmentation, including the 24-segment and single-segment layers
#[test]
fn host_gkr_matches_cpu_across_depths() {
    for depth in [1, 3, 24] {
        gkr_parity(9, depth, 300, host_inputs);
    }
    gkr_parity(11, 8, 1500, host_inputs);
}

#[cfg(feature = "cuda")]
fn device_witness(witness: &Witness) -> KeccakGkrBackend {
    KeccakGkrBackend::cuda(0, KeccakGkrInputs::Witness(witness)).unwrap()
}

#[cfg(feature = "cuda")]
fn device_inputs(shape: Shape, inputs: &[[u64; 25]]) -> KeccakGkrBackend {
    KeccakGkrBackend::cuda(0, KeccakGkrInputs::Permutations { shape, inputs }).unwrap()
}

// keep: (a) the CUDA kernels match the CPU wrapper proof byte for byte, at sizes the
// sanitizers finish within their time budget
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn cuda_wrapper_matches_cpu_bounded() {
    wrapper_parity(9, 0, device_witness);
    wrapper_parity(9, 512, device_witness);
}

// keep: (a) the CUDA kernels match the CPU wrapper proof byte for byte, up to 2^19 permutations
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn cuda_wrapper_matches_cpu() {
    wrapper_parity(9, 0, device_witness);
    wrapper_parity(9, 512, device_witness);
    wrapper_parity(12, 3000, device_witness);
    wrapper_parity(18, 1 << 18, device_witness);
    wrapper_parity(19, 1 << 19, device_witness);
}

// keep: (d) a sparse Sponge corner beyond the former 2^18 limit retains its joint coordinate
#[cfg(feature = "cuda")]
#[test]
#[ignore = "native CUDA suite"]
fn cuda_mixed_partitions_match_cpu_above_log18() {
    let (dense, point, backend) = mixed_case(19, Box::new(CudaDriver::open(0).unwrap()));
    compare_wrapper(backend.shape(), &dense, point, |_| backend);
}

// keep: (c) full CUDA proofs cover the single, odd, and power-of-two segment counts
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn cuda_gkr_matches_cpu_bounded() {
    for depth in [1, 3, 24] {
        gkr_parity(9, depth, 300, device_inputs);
    }
    gkr_parity(9, 8, 257, device_inputs);
}

// keep: (c) the CUDA layer kernels agree with the CPU on a partial input block and an odd fold row
#[cfg(feature = "cuda")]
#[test]
#[ignore = "native CUDA sanitizer suite"]
fn cuda_gkr_matches_cpu_bounded_sanitizer() {
    check_compact_layer(Box::new(CudaDriver::open(0).unwrap()));
}

fn check_compact_layer(driver: Box<dyn Driver>) {
    use binary_jolt_keccak::{rmfe_embedding, RoundEvaluations};

    let shape = Shape::new(9, 8).unwrap();
    let inputs = inputs(257);
    let mut cpu = host_inputs(shape, &inputs);
    let mut compact = KeccakGkrBackend::new(
        driver,
        KeccakGkrInputs::Permutations {
            shape,
            inputs: &inputs,
        },
    )
    .unwrap();
    let mut point = instance(compact.geometry.y_vars);
    // Include every live segment in the incoming equality weights.
    point[5] = F128::from_raw(0x76ab << 64 | 0x47);
    let weights: Vec<_> = (0..BITS as u128)
        .map(|i| F128::from_raw((i + 1) << 70 | (i ^ 5)))
        .collect();
    assert_eq!(
        compact.products(0, &point, &weights).unwrap(),
        cpu.products(0, &point, &weights).unwrap(),
    );
    let challenge = F128::from_raw(0x1234 << 64 | 0x5678);
    let powers = power_table(challenge);
    let mu = rmfe_embedding().map(|unit| {
        unit.to_le_bytes()
            .into_iter()
            .enumerate()
            .map(|(byte, subset)| powers[256 * byte + usize::from(subset)])
            .sum::<F128>()
    });
    let kappa = mu.into_iter().sum();
    for backend in [&mut cpu, &mut compact] {
        backend.prepare(0, challenge, kappa, mu).unwrap();
    }
    for round in 0..point.len() {
        let later = &point[round + 1..];
        let actual = compact.round(later).unwrap();
        let expected = cpu.round(later).unwrap();
        assert!(
            matches!((actual, expected), (RoundEvaluations::Full(a), RoundEvaluations::Full(b)) if a == b),
            "round {round}: {actual:?} != {expected:?}"
        );
        let rho = F128::from_raw(((round as u128 + 1) << 68) | 0x423);
        compact.bind(rho).unwrap();
        cpu.bind(rho).unwrap();
        if round >= SKIP {
            let rows = [3, 2, 1][round - SKIP];
            assert!(matches!(
                compact.layer.as_ref().map(|layer| &layer.stage),
                Some(Stage::Table(table)) if table.rows == rows
            ));
        }
    }
    assert_eq!(compact.finish_layer().unwrap(), cpu.finish_layer().unwrap());
    let pack = &point[..shape.n_log() - 4];
    assert_eq!(
        compact.fold_inputs(pack).unwrap(),
        cpu.fold_inputs(pack).unwrap()
    );
}

fn check_openings(witness: &Witness, point: &[F128], mut device: KeccakGkrBackend) {
    let shape = witness.shape();
    let weights = eq_table(point);
    let mut expected = vec![F128::zero(); 1 << shape.slot_log()];
    for (index, (word, &weight)) in witness.committed().zip(weights.iter().cycle()).enumerate() {
        expected[index / shape.n()] += F128::from_raw(u128::from(word)) * weight;
    }
    assert_eq!(device.middle_words(point).unwrap(), expected);
}

// keep: (c) the resident witness opens both an all-padding shard and a partially filled shard
#[cfg(feature = "cuda")]
#[test]
#[ignore = "native CUDA suite"]
fn cuda_witness_openings() {
    let shape = Shape::new(10, 12).unwrap();
    let point = instance(shape.n_log());
    for count in [0, 547] {
        let witness = Witness::generate(shape, &inputs(count)).unwrap();
        check_openings(&witness, &point, device_witness(&witness));
    }
}

// keep: (c) the resident opening weights both active inputs and a repeated padding block
#[cfg(feature = "cuda")]
#[test]
#[ignore = "native CUDA sanitizer suite"]
fn cuda_witness_openings_sanitizer() {
    check_compact_opening(Box::new(CudaDriver::open(0).unwrap()));
    let (dense, point, backend) = mixed_case(11, Box::new(CudaDriver::open(0).unwrap()));
    let witness = Witness::generate(backend.shape(), &dense).unwrap();
    check_openings(&witness, &point, backend);
}

fn check_compact_opening(driver: Box<dyn Driver>) {
    let shape = Shape::new(11, 12).unwrap();
    let witness = Witness::generate(shape, &inputs(257)).unwrap();
    let mut point = instance(shape.n_log());
    for coordinate in [1, 5, 9] {
        point[coordinate] = F128::zero();
    }
    let weights = eq_table(&point);
    let backend = KeccakGkrBackend::new(driver, KeccakGkrInputs::Witness(&witness)).unwrap();
    assert_eq!(backend.geometry.extent.groups.stored, 2);
    assert_eq!(backend.geometry.extent.groups.blocks, 4);
    assert!(!weights[256].is_zero(), "active input");
    assert!(!weights[1024].is_zero(), "repeated padding");
    check_openings(&witness, &point, backend);
}

// keep: (b) the compact fixtures materialize every witness round their kernels read
#[test]
fn compact_witness_rounds_cover_layer_and_opening() {
    check_compact_layer(Box::new(HostDriver::default()));
    check_compact_opening(Box::new(HostDriver::default()));
}

// keep: (c) the CUDA kernels on every segmentation
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn cuda_gkr_matches_cpu_across_depths() {
    for depth in [1, 2, 3, 4, 6, 8, 12, 24] {
        gkr_parity(10, depth, 1000, device_inputs);
    }
    gkr_parity(14, 2, 9000, device_inputs);
}

// keep: (b) a walk that ran before reporting failure must never be replayed
#[test]
fn failed_walk_prevents_reuse() {
    let shape = Shape::new(9, 3).unwrap();
    for opening in [false, true] {
        let (mut backend, faults) = faulty(shape, &inputs(300));
        let point = instance(shape.y_vars());
        let weights = instance(BITS);
        let products = |b: &mut KeccakGkrBackend| b.products(0, &point, &weights);
        let middle = |b: &mut KeccakGkrBackend| b.middle_words(&instance(9));
        if opening {
            let _ = products(&mut backend).unwrap();
        }
        faults.lock().unwrap().fail_after_walk = true;
        let error = if opening {
            middle(&mut backend).unwrap_err()
        } else {
            products(&mut backend).unwrap_err()
        };
        assert!(matches!(
            error,
            KeccakGkrError::Driver {
                operation: "after walk",
                ..
            }
        ));
        let calls = faults.lock().unwrap().calls;
        let launches = faults.lock().unwrap().launches;
        assert!(backend.layer.is_none());
        assert!(matches!(
            products(&mut backend),
            Err(KeccakGkrError::Poisoned)
        ));
        assert!(matches!(
            middle(&mut backend),
            Err(KeccakGkrError::Poisoned)
        ));
        assert!(matches!(
            backend.fold_inputs(&instance(5)),
            Err(KeccakGkrError::Poisoned)
        ));
        assert_eq!(faults.lock().unwrap().calls, calls);
        assert_eq!(faults.lock().unwrap().launches, launches);
    }
}

// keep: (d) a products call that fails after its first device write drops the earlier layer
#[test]
fn failed_products_drops_the_layer() {
    let shape = Shape::new(9, 3).unwrap();
    let (mut backend, faults) = faulty(shape, &inputs(300));
    let point = instance(backend.geometry.y_vars);
    let weights: Vec<F128> = (0..BITS as u128)
        .map(|i| F128::from_raw(i << 70 | 5))
        .collect();
    for previous in [0, 1] {
        let _ = backend.products(previous, &point, &weights).unwrap();
        faults.lock().unwrap().calls = 0;
        let expected = backend.products(1, &point, &weights).unwrap();
        let calls = faults.lock().unwrap().calls;
        for k in 0..calls {
            let _ = backend.products(previous, &point, &weights).unwrap();
            *faults.lock().unwrap() = Faults {
                fail_at: k,
                ..Faults::default()
            };
            assert!(backend.products(1, &point, &weights).is_err());
            assert!(backend.layer.is_none(), "call {k}");
            faults.lock().unwrap().fail_at = usize::MAX;
            assert_eq!(backend.products(1, &point, &weights).unwrap(), expected);
        }
    }
}

// keep: (d) a device failure at any call of a layer leaves no unfinished layer, and a fresh
// proof on the same backend still matches the CPU
#[test]
fn failed_layer_calls_drop_the_layer() {
    let shape = Shape::new(9, 2).unwrap();
    let inputs = inputs(300);
    let witness = Witness::generate(shape, &inputs).unwrap();
    let output = OutputClaim::of_inputs(shape, &inputs, instance(9)).unwrap();
    let expected =
        binary_jolt_keccak_gkr::prove(&mut native(), &witness, &output, policy()).unwrap();
    let (mut backend, faults) = faulty(shape, &inputs);
    let prove = |backend: &mut KeccakGkrBackend| {
        binary_jolt_keccak_gkr::prove_with_backend(&mut native(), backend, &output, policy())
    };
    faults.lock().unwrap().calls = 0;
    assert_eq!(prove(&mut backend).unwrap().0, expected.0);
    // Every kind of layer call occurs by the first layer's endpoint download.
    let first_endpoint = faults.lock().unwrap().endpoints[0];
    for k in 0..=first_endpoint {
        *faults.lock().unwrap() = Faults {
            fail_at: k,
            ..Faults::default()
        };
        assert!(prove(&mut backend).is_err());
        // Only a finished layer, which no later layer call reads, may outlive a failure.
        let y_vars = backend.geometry.y_vars;
        let unfinished = backend.layer.as_ref().is_some_and(
            |layer| !matches!(&layer.stage, Stage::Table(table) if table.bound == y_vars),
        );
        assert!(!unfinished, "call {k}");
    }
    faults.lock().unwrap().fail_at = usize::MAX;
    let (messages, claims, _) = prove(&mut backend).unwrap();
    assert_eq!(messages, expected.0);
    assert_eq!(claims, expected.1);
}

// keep: (c) the planned peak includes all scratch and staging and every layer reuses one arena
#[test]
fn arena_peak_and_walk_cost() {
    for k in 18..=24 {
        let shape = Shape::new(k, 12).unwrap();
        let n = shape.n();
        let bytes = KeccakGkrBackend::arena_bytes(shape, Some(n / 2), Some(n / 2)).unwrap();
        // 400 B of slices, 300 B of folds, two 1/4 B equality tables,
        // two points and fixed layer and opening buffers.
        assert_eq!(bytes, 700 * n + n / 2 + 914_688 + 32 * k);
        assert!(bytes <= MAX_ARENA_BYTES);
        let sparse = KeccakGkrBackend::arena_bytes(shape, Some(257), Some(1)).unwrap();
        assert!(sparse < 3_000_000 + n / 4);
    }
    let shape = Shape::new(11, 12).unwrap();
    let states = inputs(700);
    let (mut backend, record) = faulty(shape, &states);
    let output = OutputClaim::of_inputs(shape, &states, instance(11)).unwrap();
    let _ =
        binary_jolt_keccak_gkr::prove_with_backend(&mut native(), &mut backend, &output, policy())
            .unwrap();
    let log = record.lock().unwrap();
    assert_eq!(
        log.allocations,
        [KeccakGkrBackend::arena_bytes(shape, Some(700), None).unwrap()]
    );
    let openings = 25 * shape.segments() * (1 + 16 * 64);
    let per_layer = 47 + 81 + BITS + 3 * (shape.y_vars() - SKIP);
    assert_eq!(
        log.downloaded,
        (openings + shape.depth() * per_layer) * FIELD_BYTES
    );
    let mut walks = vec![(0, 12)];
    walks.extend((1..=12).rev().map(|i| (i, i - 1)));
    assert_eq!(log.walks, walks);
    // Seed, both openings with eq, walks, then eq/products/skip/build and the remaining folds.
    assert_eq!(
        log.launches,
        5 + walks.len() + shape.depth() * (4 + shape.y_vars() - SKIP)
    );
}
