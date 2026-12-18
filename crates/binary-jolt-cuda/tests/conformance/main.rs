#![expect(
    clippy::unwrap_used,
    reason = "device and CPU reference failures fail conformance"
)]

mod schedule;
mod support;

use binary_jolt_cuda::ops::{add, bind, bind_round, eq, mul, round, split_eq, sum};
use binary_jolt_cuda::{
    fits, Device, DeviceTable, GpuError, OpError, PinnedUpload, ProofContext, Refusal, Scalar,
    Shape, DEVICE_BYTES,
};
use binary_jolt_cuda_test_probes::fold;
use binary_jolt_kernels::round::{
    eq::{eq_table, split_eq as cpu_split_eq},
    DenseProducts, ProductTerm,
};
use jolt_field::F128;
use jolt_poly::{bind_prefix_in_place, UnivariatePoly};
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use std::mem::size_of;
use std::sync::Arc;
use std::thread;

const LOG_MAX_LEN: u32 = 20;
const MAX_LEN: usize = 1 << LOG_MAX_LEN;
const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

fn proof(shape: &Shape) -> ProofContext {
    Device::new(0, shape).unwrap().begin().unwrap()
}

fn edge_lengths() -> Vec<usize> {
    let mut lengths: Vec<_> = (1..=LOG_MAX_LEN)
        .flat_map(|k| {
            let power = 1_usize << k;
            [power - 1, power, power + 1]
        })
        .filter(|&len| len <= MAX_LEN)
        .collect();
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

fn from_limbs(lo: u64, hi: u64) -> F128 {
    F128::from_raw(u128::from(lo) | (u128::from(hi) << 64))
}

fn random_values(rng: &mut ChaCha20Rng, len: usize) -> Vec<F128> {
    (0..len)
        .map(|_| from_limbs(rng.next_u64(), rng.next_u64()))
        .collect()
}

fn assert_table(op: &str, actual: &[F128], expected: &[F128]) {
    assert_eq!(actual.len(), expected.len(), "{op} length");
    if let Some((index, (actual, expected))) = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (actual, expected))| actual != expected)
    {
        assert_eq!(actual, expected, "{op}, first mismatch at index {index}");
    }
}

// keep: (c) vector arithmetic and grid reduction match the CPU field across block boundaries
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn vector_ops_match_cpu() {
    let mut shape = Shape::new(LOG_MAX_LEN, 1, Vec::new());
    let [left_id, right_id, output_id] = [(); 3].map(|()| shape.table(MAX_LEN, 0..=0).unwrap());
    let reduced_id = shape.table(1, 0..=0).unwrap();
    let ctx = proof(&shape);
    let mut rng = ChaCha20Rng::seed_from_u64(0x69be);
    for len in edge_lengths() {
        let left = random_values(&mut rng, len);
        let right = random_values(&mut rng, len);
        let left_dev = DeviceTable::from_host(&ctx, left_id, &left).unwrap();
        let right_dev = DeviceTable::from_host(&ctx, right_id, &right).unwrap();
        let output = mul(&left_dev, &right_dev, output_id).unwrap();
        let expected: Vec<_> = left.iter().zip(&right).map(|(&a, &b)| a * b).collect();
        assert_table("mul", &output.to_host().unwrap(), &expected);
        drop(output);
        let output = add(&left_dev, &right_dev, output_id).unwrap();
        let reduced = sum(&output, reduced_id).unwrap();
        let expected: Vec<_> = left.iter().zip(&right).map(|(&a, &b)| a + b).collect();
        assert_table("add", &output.to_host().unwrap(), &expected);
        assert_eq!(
            reduced.to_host().unwrap(),
            [expected.into_iter().sum::<F128>()],
            "sum, {len}"
        );
    }
}

// keep: (b) NVIDIA bug 7129386 loses the high word of a CLMAD result
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn clmad_boundaries_match_cpu() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x1280);
    let mut operands = Vec::new();
    // Make the low limb, high limb or Karatsuba cross operand small while
    // leaving the other limb free to carry high bits through the product.
    let small_operand = |position, small, other| match position {
        0 => from_limbs(small, other),
        1 => from_limbs(other, small),
        _ => from_limbs(other, other ^ small),
    };
    for small in 0..=3 {
        for position in 0..3 {
            let x = small_operand(position, small, rng.next_u64());
            let y = from_limbs(rng.next_u64(), rng.next_u64());
            operands.extend([(x, y), (y, x)]);
            for other in 0..=3 {
                for other_position in 0..3 {
                    operands.push((x, small_operand(other_position, other, rng.next_u64())));
                }
            }
        }
        // Both halves of the Karatsuba addend (lo·lo + hi·hi) can be small.
        operands.push((from_limbs(small, rng.next_u64()), ONE));
        operands.push((
            from_limbs(1 << 63, rng.next_u64()),
            F128::from_raw(u128::from(small) << 1),
        ));
    }
    let (left, right): (Vec<_>, Vec<_>) = operands.into_iter().unzip();
    let mut shape = Shape::new(10, 1, Vec::new());
    let [left_id, right_id, output_id] = [(); 3].map(|()| shape.table(left.len(), 0..=0).unwrap());
    let ctx = proof(&shape);
    let left_dev = DeviceTable::from_host(&ctx, left_id, &left).unwrap();
    let right_dev = DeviceTable::from_host(&ctx, right_id, &right).unwrap();
    let output = mul(&left_dev, &right_dev, output_id).unwrap();
    let expected: Vec<_> = left.iter().zip(&right).map(|(&a, &b)| a * b).collect();
    assert_table(
        "small clmad operands",
        &output.to_host().unwrap(),
        &expected,
    );
    let raw_input: Vec<_> = left.iter().copied().map(F128::to_raw).collect();
    assert_eq!(
        fold(&raw_input).unwrap(),
        raw_input,
        "clmad constant folding"
    );
}

// keep: (c) full and Gruen equality tables agree with the CPU's point order and scaling
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn equality_tables_match_cpu() {
    let mut shape = Shape::new(LOG_MAX_LEN, 1, Vec::new());
    let max_split_vars = (2 * LOG_MAX_LEN + 1) as usize;
    let point_id = shape.table(max_split_vars, 0..=0).unwrap();
    let scale_id = shape.table(2, 0..=0).unwrap();
    let full_id = shape.table(MAX_LEN, 0..=0).unwrap();
    let [inner_id, outer_id] = [(); 2].map(|()| shape.table(MAX_LEN, 0..=0).unwrap());
    let ctx = proof(&shape);
    let mut rng = ChaCha20Rng::seed_from_u64(0x1889);
    for len in edge_lengths() {
        let vars = len.next_power_of_two().ilog2() as usize;
        let point = random_values(&mut rng, vars);
        let scale = from_limbs(rng.next_u64(), rng.next_u64());
        let point_dev = DeviceTable::from_host(&ctx, point_id, &point).unwrap();
        let scale_dev = DeviceTable::from_host(&ctx, scale_id, &[ZERO, scale]).unwrap();
        let full = eq(&point_dev, Scalar::Device(&scale_dev, 1), len, full_id).unwrap();
        assert_table(
            "full eq prefix",
            &full.to_host().unwrap(),
            &eq_table(&point, Some(scale))[..len],
        );
    }
    for vars in 1..=max_split_vars {
        let point = random_values(&mut rng, vars);
        let point_dev = DeviceTable::from_host(&ctx, point_id, &point).unwrap();
        let [inner, outer] = split_eq(&point_dev, inner_id, outer_id).unwrap();
        let reference = cpu_split_eq(&point, None).unwrap();
        assert_table(
            "split eq inner table",
            &inner.to_host().unwrap(),
            reference.e_in_current(),
        );
        assert_table(
            "split eq outer table",
            &outer.to_host().unwrap(),
            reference.e_out_current(),
        );
    }
}

fn cpu_round(left: &[F128], right: &[F128]) -> [F128; 3] {
    let size = left.len().next_power_of_two().max(2);
    let tables = [left, right]
        .map(|input| {
            let mut padded = input.to_vec();
            padded.resize(size, ZERO);
            padded
        })
        .into();
    let product = DenseProducts::<3>::new(
        tables,
        vec![ProductTerm {
            coefficient: ONE,
            factors: vec![0, 1],
        }],
        size.ilog2() as usize,
    )
    .unwrap();
    let poly = UnivariatePoly::new(product.message());
    [0, 1, 2].map(|node| poly.evaluate(F128::from_raw(node)))
}

// keep: (c) bind and fused round match CPU dense products, including incomplete pairs
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn dense_rounds_match_cpu() {
    let mut shape = Shape::new(LOG_MAX_LEN, 1, Vec::new());
    let [left_id, right_id] = [(); 2].map(|()| shape.table(MAX_LEN, 0..=0).unwrap());
    let [bound_left_id, bound_right_id] =
        [(); 2].map(|()| shape.table(MAX_LEN / 2, 0..=0).unwrap());
    let scalar_id = shape.table(2, 0..=0).unwrap();
    let output_id = shape.table(3, 0..=0).unwrap();
    let ctx = proof(&shape);
    let mut rng = ChaCha20Rng::seed_from_u64(0x5cae);
    for len in edge_lengths() {
        let mut left = random_values(&mut rng, len);
        let mut right = random_values(&mut rng, len);
        let challenge = from_limbs(rng.next_u64(), rng.next_u64());
        let boundary = from_limbs(rng.next_u64(), rng.next_u64());
        let left_dev = DeviceTable::from_host(&ctx, left_id, &left).unwrap();
        let right_dev = DeviceTable::from_host(&ctx, right_id, &right).unwrap();
        let scalars = DeviceTable::from_host(&ctx, scalar_id, &[boundary, challenge]).unwrap();

        let output = round(&left_dev, &right_dev, output_id).unwrap();
        assert_eq!(
            output.to_host().unwrap(),
            cpu_round(&left, &right),
            "round, {len}"
        );

        let bound_left = bind(
            &left_dev,
            Scalar::Host(challenge),
            Scalar::Device(&scalars, 0),
            bound_left_id,
        )
        .unwrap();
        let mut expected = left.clone();
        let _ = bind_prefix_in_place(&mut expected, challenge, boundary);
        assert_table("bind", &bound_left.to_host().unwrap(), &expected);

        drop(bound_left);
        drop(output);
        let [bound_left, bound_right, output] = bind_round(
            &left_dev,
            &right_dev,
            Scalar::Device(&scalars, 1),
            bound_left_id,
            bound_right_id,
            output_id,
        )
        .unwrap();
        let _ = bind_prefix_in_place(&mut left, challenge, ZERO);
        let _ = bind_prefix_in_place(&mut right, challenge, ZERO);
        assert_eq!(
            output.to_host().unwrap(),
            cpu_round(&left, &right),
            "fused round, {len}"
        );
        assert_table("fused left bind", &bound_left.to_host().unwrap(), &left);
        assert_table("fused right bind", &bound_right.to_host().unwrap(), &right);
    }
}

// keep: (a) three uploads reuse both pinned slots and a planned arena region while consumers run
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn arena_reuse_orders_pinned_uploads_and_compute() {
    let entries = 1 << 17;
    let mut shape = Shape::new(LOG_MAX_LEN, 1, Vec::new());
    let first_id = shape.table(entries, 0..=0).unwrap();
    let reused_id = shape.table(entries, 1..=1).unwrap();
    let [first_out, second_out, third_out] = [(); 3].map(|()| shape.table(1, 0..=2).unwrap());
    let mut oversized = Shape::new(LOG_MAX_LEN, 1, Vec::new());
    let foreign = oversized
        .table::<F128>(DEVICE_BYTES as usize / size_of::<F128>(), 0..=0)
        .unwrap();
    assert!(matches!(fits(&oversized), Err(Refusal::Exceeds { .. })));
    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    assert!(matches!(device.begin(), Err(GpuError::Busy { .. })));
    assert!(matches!(
        DeviceTable::from_host(&ctx, foreign, &[ZERO]),
        Err(GpuError::Op(OpError::ForeignTable))
    ));

    let upload = PinnedUpload::new(&ctx, entries).unwrap();
    let mut rng = ChaCha20Rng::seed_from_u64(0x576f);
    let mut host = random_values(&mut rng, entries);
    let expected_first = host.iter().copied().sum::<F128>();
    let staged = upload.stage(&host).unwrap();
    assert!(matches!(
        upload.stage(&host),
        Err(GpuError::Op(OpError::UploadBusy))
    ));
    let first = staged.submit(first_id).unwrap();
    let shared = first.clone();
    drop(first);
    assert!(matches!(
        DeviceTable::from_host(&ctx, first_id, &[ZERO]),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    assert!(matches!(
        DeviceTable::from_host(&ctx, reused_id, &[ZERO]),
        Err(GpuError::Op(OpError::Overlap { .. }))
    ));

    let consumer = shared.clone();
    let first_sum = thread::spawn(move || sum(&consumer, first_out).unwrap())
        .join()
        .unwrap();
    assert!(matches!(
        add(&shared, &first_sum, second_out),
        Err(GpuError::Op(OpError::LengthMismatch { .. }))
    ));
    assert!(matches!(
        add(&shared, &shared, second_out),
        Err(GpuError::Op(OpError::Capacity { .. }))
    ));
    assert!(matches!(
        eq(&first_sum, Scalar::Device(&first_sum, 1), 1, second_out),
        Err(GpuError::Op(OpError::ScalarIndex { .. }))
    ));
    drop(shared);

    host.reverse();
    host[1] += ONE;
    let reused = upload.upload(reused_id, &host).unwrap();
    let second_sum = sum(&reused, second_out).unwrap();
    drop(reused);

    host[0] += F128::from_raw(2);
    let expected_third = host.iter().copied().sum::<F128>();
    let reused = upload.upload(reused_id, &host).unwrap();
    let third_sum = sum(&reused, third_out).unwrap();
    assert_eq!(first_sum.to_host().unwrap(), [expected_first]);
    assert_eq!(second_sum.to_host().unwrap(), [expected_first + ONE]);
    assert_eq!(third_sum.to_host().unwrap(), [expected_third]);
    assert_table("last pinned upload", &reused.to_host().unwrap(), &host);
}

// keep: (a) mixed-mode adoption supplies a destination for every seam element type
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn adopts_without_caller_table_ids() {
    let mut shape = Shape::new(10, 1, Vec::new());
    shape.adoption::<F128>(2, 0..=0).unwrap();
    shape.adoption::<u64>(2, 0..=0).unwrap();
    shape.adoption::<u32>(2, 0..=0).unwrap();
    shape.adoption::<u16>(2, 0..=0).unwrap();
    shape.adoption::<u8>(2, 0..=0).unwrap();
    shape.adoption::<u8>(1, 0..=0).unwrap();
    let ctx = proof(&shape);

    assert!(matches!(
        ctx.adopt(Arc::new(vec![0i8])),
        Err(GpuError::Op(OpError::AdoptionUnavailable { .. }))
    ));
    let large = ctx.adopt(Arc::new(vec![5u8, 6])).unwrap();
    assert_eq!(large.to_host().unwrap(), [5, 6]);
    drop(large);

    let fields = ctx.adopt(Arc::new(vec![ONE, ZERO])).unwrap();
    let words = ctx.adopt(Arc::new(vec![u64::MAX, 7])).unwrap();
    let wide = ctx.adopt(Arc::new(vec![u32::MAX, 8])).unwrap();
    let narrow = ctx.adopt(Arc::new(vec![u16::MAX, 9])).unwrap();
    let byte = ctx.adopt(Arc::new(vec![11u8])).unwrap();
    let bytes = ctx.adopt(Arc::new(vec![u8::MAX, 10])).unwrap();
    assert!(matches!(
        ctx.adopt(Arc::new(vec![0u8])),
        Err(GpuError::Op(OpError::AdoptionUnavailable { .. }))
    ));
    assert_eq!(byte.to_host().unwrap(), [11]);
    assert_eq!(fields.to_host().unwrap(), [ONE, ZERO]);
    assert_eq!(words.to_host().unwrap(), [u64::MAX, 7]);
    assert_eq!(wide.to_host().unwrap(), [u32::MAX, 8]);
    assert_eq!(narrow.to_host().unwrap(), [u16::MAX, 9]);
    assert_eq!(bytes.to_host().unwrap(), [u8::MAX, 10]);
}
