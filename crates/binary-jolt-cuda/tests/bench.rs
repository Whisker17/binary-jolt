use std::error::Error;
use std::mem::size_of;
use std::num::NonZeroU32;
use std::time::{Duration, Instant};

use binary_jolt_cuda::ops::{bind, bind_round, mul, round, sum, Scalar};
use binary_jolt_cuda::schedule::{SchedulePlan, TailMode};
use binary_jolt_cuda::{Device, DeviceTable, GpuError, PinnedUpload, ProofContext, Shape};
use binary_jolt_cuda_test_probes::mul_chain;
use binary_jolt_transcript::schedule::{Op, Values};
use binary_jolt_transcript::{prepare_public_grind, LaneKeccak, LANE_RATE_BYTES};
use jolt_field::F128;
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

#[path = "conformance/support/mod.rs"]
mod support;

use support::{batch_values, dense_schedule, draw, schedule, snapshot, DenseFixture};

const WARMUP: usize = 4;
const REPEATS: usize = 16;
const SYMBOL_BYTES: usize = size_of::<F128>();
const CHALLENGE: F128 = F128::from_raw(0x9e37_79b9_7f4a_7c15_6a09_e667_f3bc_c909);
const ZERO: F128 = F128::from_raw(0);

// RTX 5090 working constants that the benchmark reports compare against.
const DRAM_GB_S: f64 = 1_700.0;
const F128_GMUL_S: f64 = 140.0;
const LAUNCH_US: f64 = 2.84;
const PINNED_H2D_GB_S: f64 = 27.6;

fn measure_kernel(
    ctx: &ProofContext,
    op: &str,
    entries: usize,
    bytes: usize,
    multiplies: usize,
    mut enqueue: impl FnMut() -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    for _ in 0..WARMUP {
        enqueue()?;
    }
    ctx.sync()?;
    let start = Instant::now();
    for _ in 0..REPEATS {
        enqueue()?;
    }
    ctx.sync()?;
    report_kernel(op, entries, bytes, multiplies, start.elapsed(), "wall");
    Ok(())
}

#[expect(
    clippy::print_stdout,
    reason = "the hardware runner captures JSON metrics"
)]
fn report_kernel(
    op: &str,
    entries: usize,
    bytes: usize,
    multiplies: usize,
    elapsed: Duration,
    clock: &str,
) {
    let seconds = elapsed.as_secs_f64() / REPEATS as f64;
    let time_us = seconds * 1e6;
    let dram_gb_s = bytes as f64 / seconds / 1e9;
    let f128_gmul_s = multiplies as f64 / seconds / 1e9;
    let floor_us = (bytes as f64 / DRAM_GB_S).max(multiplies as f64 / F128_GMUL_S) * 1e-3;
    let floor_ratio = time_us / floor_us;
    println!(
        "{{\"op\":\"{op}\",\"entries\":{entries},\"repeats\":{REPEATS},\
         \"launches_per_op\":1,\"{clock}_us\":{time_us:.6},\
         \"logical_bytes_per_op\":{bytes},\"f128_mul_per_op\":{multiplies},\
         \"logical_dram_gb_s\":{dram_gb_s:.6},\"f128_gmul_s\":{f128_gmul_s:.6},\
         \"rtx5090_dram_gb_s\":{DRAM_GB_S},\"rtx5090_f128_gmul_s\":{F128_GMUL_S},\
         \"rtx5090_launch_us\":{LAUNCH_US},\"rtx5090_floor_us\":{floor_us:.6},\
         \"{clock}_over_floor\":{floor_ratio:.6}}}"
    );
}

// keep: (a) records the requested hardware rates through the public device operations
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(
    clippy::print_stdout,
    reason = "the hardware runner captures JSON metrics"
)]
fn device_rates() -> Result<(), Box<dyn Error>> {
    let max_entries = 1 << 26;
    let mut shape = Shape::new(26, 1, Vec::new());
    let left_id = shape.table::<F128>(max_entries, 0..=0)?;
    let right_id = shape.table::<F128>(max_entries, 0..=0)?;
    let bound_left_id = shape.table::<F128>(max_entries / 2, 0..=0)?;
    let bound_right_id = shape.table::<F128>(max_entries / 2, 0..=0)?;
    let result_id = shape.table::<F128>(3, 0..=0)?;
    let device = Device::new(0, &shape)?;
    let ctx = device.begin()?;

    let entries = 1 << 20;
    let rounds = 64;
    let elapsed = mul_chain(
        &vec![CHALLENGE.to_raw(); entries],
        CHALLENGE.to_raw(),
        rounds,
        WARMUP as u32,
        NonZeroU32::new(REPEATS as u32).ok_or("benchmark requires at least one repetition")?,
    )?;
    report_kernel(
        "mul_chain",
        entries,
        2 * entries * SYMBOL_BYTES,
        entries * rounds as usize,
        elapsed,
        "device",
    );

    for entries in [1 << 24, max_entries] {
        let mut values = vec![CHALLENGE; entries];
        let left = DeviceTable::from_host(&ctx, left_id, &values)?;
        values.fill(F128::from_raw(0xbb67_ae85_84ca_a73b_243f_6a88_85a3_08d3));
        let right = DeviceTable::from_host(&ctx, right_id, &values)?;
        drop(values);
        let input_bytes = entries * SYMBOL_BYTES;
        let eval_bytes = 3 * SYMBOL_BYTES;

        if entries <= max_entries / 2 {
            measure_kernel(&ctx, "mul", entries, 3 * input_bytes, entries, || {
                mul(&left, &right, bound_left_id).map(drop)
            })?;
        }
        measure_kernel(&ctx, "sum", entries, input_bytes + SYMBOL_BYTES, 0, || {
            sum(&left, result_id).map(drop)
        })?;
        measure_kernel(
            &ctx,
            "bind",
            entries,
            3 * input_bytes / 2,
            entries / 2,
            || {
                bind(
                    &left,
                    Scalar::Host(CHALLENGE),
                    Scalar::Host(ZERO),
                    bound_left_id,
                )
                .map(drop)
            },
        )?;
        measure_kernel(
            &ctx,
            "round",
            entries,
            2 * input_bytes + eval_bytes,
            3 * entries / 2,
            || round(&left, &right, result_id).map(drop),
        )?;
        measure_kernel(
            &ctx,
            "bind_round",
            entries,
            3 * input_bytes + eval_bytes,
            entries + 3 * entries / 4,
            || {
                bind_round(
                    &left,
                    &right,
                    Scalar::Host(CHALLENGE),
                    bound_left_id,
                    bound_right_id,
                    result_id,
                )
                .map(drop)
            },
        )?;
    }

    let entries = 1 << 23;
    let upload = PinnedUpload::new(&ctx, entries)?;
    let values = vec![CHALLENGE; entries];
    let mut elapsed = Duration::ZERO;
    for iteration in 0..WARMUP + REPEATS {
        let staged = upload.stage(&values)?;
        let start = Instant::now();
        drop(staged.submit(left_id)?);
        ctx.sync()?;
        if iteration >= WARMUP {
            elapsed += start.elapsed();
        }
    }
    let bytes = entries * SYMBOL_BYTES;
    let seconds = elapsed.as_secs_f64() / REPEATS as f64;
    let wall_us = seconds * 1e6;
    let gb_s = bytes as f64 / seconds / 1e9;
    let fraction = gb_s / PINNED_H2D_GB_S;
    println!(
        "{{\"op\":\"pinned_h2d\",\"entries\":{entries},\"repeats\":{REPEATS},\
         \"launches_per_op\":0,\"copies_per_op\":1,\"wall_us\":{wall_us:.6},\
         \"bytes_per_op\":{bytes},\"gb_s\":{gb_s:.6},\
         \"rtx5090_pinned_h2d_gb_s\":{PINNED_H2D_GB_S},\
         \"fraction_of_reference\":{fraction:.6},\"target_fraction\":0.9}}"
    );
    Ok(())
}

fn measure<T, E>(mut run: impl FnMut() -> Result<T, E>) -> Result<(f64, T), E> {
    for _ in 0..WARMUP {
        let _ = run()?;
    }
    let start = Instant::now();
    let result = run()?;
    for _ in 1..REPEATS {
        let _ = run()?;
    }
    Ok((start.elapsed().as_secs_f64() / REPEATS as f64, result))
}

// keep: (a) compares the production tail routes and records native sponge and grind rates
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
#[expect(
    clippy::print_stdout,
    clippy::unwrap_used,
    reason = "fixed schedule geometry and JSON metrics"
)]
fn device_transcript_rates() -> Result<(), Box<dyn Error>> {
    const SESSION: [u8; TAG_BYTES] = protocol_tag(b"gpu schedule rates");
    let mut transcript = ProverState::<LaneKeccak>::new_with_seed(&SESSION.into(), &37u64, [0; 32]);
    let start = snapshot(&mut transcript);
    for log_pairs in 10..=16 {
        let rounds = log_pairs + 1;
        let entries = 1usize << rounds;
        let initial = batch_values(ZERO, rounds);
        let input = vec![CHALLENGE; entries];
        let schedule = dense_schedule(rounds, None, None).unwrap();
        let fixture = DenseFixture::new(schedule, rounds, &input, &input)?;
        let prepared = fixture.plan.prepare(&fixture.ctx)?;
        let producer = fixture.producer();
        for (route, mode) in [
            ("per_round", TailMode::PerRound),
            ("persistent", TailMode::Persistent),
            ("graph", TailMode::Graph),
            ("auto", TailMode::Auto),
        ] {
            let launches = prepared.launches(&producer, mode)?;
            let (seconds, _) = measure(|| prepared.run(&start, &initial, &producer, mode))?;
            let pairs = entries / 2;
            let batch_us = seconds * 1e6;
            let round_us = batch_us / f64::from(rounds);
            println!(
                "{{\"op\":\"sumcheck_tail\",\"route\":\"{route}\",\"pairs\":{pairs},\"rounds\":{rounds},\
                 \"launches_per_batch\":{launches},\"wall_batch_us\":{batch_us:.6},\"wall_round_us\":{round_us:.6}}}"
            );
        }
    }

    let draws = 8192;
    let mut shape = Shape::new(0, 1, Vec::new());
    let squeeze = schedule((draws, 0, 0), None, [draw(0, draws)]).unwrap();
    let plan = SchedulePlan::new(&mut shape, squeeze)?;
    let bits_to_measure = [16, 20, 24];
    let grind = bits_to_measure.map(|bits| {
        let op = Op::Grind { bits, nonce: 0 };
        SchedulePlan::new(&mut shape, schedule((0, 0, 1), None, [op]).unwrap())
    });
    let ctx = Device::new(0, &shape)?.begin()?;
    let values = Values::new((0..draws).map(|_| None), vec![]);
    let squeeze = plan.prepare(&ctx)?;
    let (seconds, _) = measure(|| squeeze.run(&start, &values, &(), TailMode::Persistent))?;
    assert_eq!(start.squeeze_pos, LANE_RATE_BYTES);
    let permutations = draws as usize * SYMBOL_BYTES / LANE_RATE_BYTES;
    let rate = permutations as f64 / seconds;
    println!("{{\"op\":\"sponge_squeeze\",\"permutations\":{permutations},\"wall_keccak_f_per_s\":{rate:.6}}}");

    let host = prepare_public_grind(&transcript)?;
    for (bits, plan) in bits_to_measure.into_iter().zip(grind) {
        let plan = plan?;
        let prepared = plan.prepare(&ctx)?;
        let values = Values::new([], vec![]);
        let (seconds, run) = measure(|| prepared.run(&start, &values, &(), TailMode::PerRound))?;
        let nonce = run
            .records
            .nonces
            .first()
            .and_then(|&nonce| nonce)
            .ok_or("grind returned no nonce")?;
        let wall_us = seconds * 1e6;
        println!("{{\"op\":\"grind\",\"bits\":{bits},\"nonce\":{nonce},\"wall_us\":{wall_us:.6}}}");
        let (seconds, expected) = measure(|| host.search(bits))?;
        assert_eq!(expected, Some(nonce));
        let wall_us = seconds * 1e6;
        println!(
            "{{\"op\":\"host_grind\",\"bits\":{bits},\"nonce\":{nonce},\"wall_us\":{wall_us:.6}}}"
        );
    }
    Ok(())
}
