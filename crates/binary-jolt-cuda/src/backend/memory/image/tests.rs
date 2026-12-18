#![expect(clippy::unwrap_used, reason = "fixture failures fail the benchmark")]

use std::time::{Duration, Instant};

use binary_jolt_transcript::LaneKeccak;
use jolt_field::F128;
use jolt_transcript::{protocol_tag, ProverState};
use tracing::Level;
use tracing_subscriber::fmt::format::FmtSpan;

use super::{
    word_weights, ImageInitEval, ImageSource, MemoryImageBatchInputPoints,
    MemoryImageBatchSumchecks, OnDevice, StagedImage, WireOutput, LANES,
};
use crate::device::{Device, DeviceTelemetry, Shape};

// keep: (a) performance gate for the committed image batch with a 32 MiB upload and independently known image claims
#[test]
#[ignore = "RTX 5090 warm latency benchmark; run alone with --show-output"]
fn warm_memory_image_large() {
    const LOG_WORDS: usize = 22;
    const WARM_SAMPLES: usize = 7;
    const IMAGE_BYTES: u64 = (1 << LOG_WORDS) * 8;
    const ROW: [u64; 4] = [
        0x5555_5555_5555_5555,
        0x3333_3333_3333_3333,
        0xcccc_cccc_cccc_cccc,
        0xaaaa_aaaa_aaaa_aaaa,
    ];

    let mut shape = Shape::new(6, 1, Vec::new());
    shape.memory_image(LOG_WORDS).unwrap();
    let layout = shape.memory_layouts().image.as_ref().unwrap();
    let geometry = layout.geometry();
    let packed: [F128; 2] = std::array::from_fn(|pair| {
        let low = u128::from(ROW[2 * pair]);
        let high = u128::from(ROW[2 * pair + 1]);
        F128::from_raw(low | high << 64)
    });
    let staged = StagedImage {
        digest: [0; 32],
        start: 0,
        geometry,
        source: ImageSource::Standalone(packed.repeat(geometry.rows())),
    };
    assert_eq!(std::mem::size_of_val(staged.words()) as u64, IMAGE_BYTES);
    let a_ram: Vec<_> = (1..=LOG_WORDS as u128).map(F128::from_raw).collect();
    let r_bit: Vec<_> = (41..47).map(F128::from_raw).collect();
    let relation =
        ImageInitEval::new(a_ram.clone(), r_bit.clone(), staged.start, LOG_WORDS).unwrap();
    let columns: [F128; LANES] =
        std::array::from_fn(|lane| F128::from_raw(u128::from((ROW[lane / 64] >> (lane % 64)) & 1)));
    let expected = word_weights(&a_ram[..2], &r_bit)
        .unwrap()
        .iter()
        .zip(columns)
        .map(|(&weight, column)| weight * column)
        .sum::<F128>();

    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    let tag = protocol_tag(b"memory.image warm benchmark");
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(Level::INFO)
        .with_span_events(FmtSpan::CLOSE)
        .with_test_writer()
        .finish();
    let run = |warm| {
        let mut transcript = ProverState::<LaneKeccak>::new_with_seed(&tag.into(), &0_u64, [0; 32]);
        let before = DeviceTelemetry::now();
        let start = Instant::now();
        let (proof, output) = tracing::info_span!("cuda.memory.image", warm).in_scope(|| {
            let admitted = tracing::info_span!("cuda.memory.image.admit").in_scope(|| {
                layout
                    .admit_batch(
                        MemoryImageBatchSumchecks {
                            image_init_eval: relation.clone(),
                        },
                        MemoryImageBatchInputPoints {
                            image_init_eval: relation.input_points(),
                        },
                    )
                    .unwrap()
                    .unwrap()
            });
            layout
                .run_device(
                    admitted,
                    &mut transcript,
                    &mut WireOutput::default(),
                    |offset| OnDevice::open(&ctx, layout, &staged, offset),
                )
                .unwrap()
        });
        let elapsed = start.elapsed();
        let traffic = DeviceTelemetry::now().since(before);
        assert_eq!(proof.ram_initial_image, expected);
        assert_eq!(output.face_claim().columns, columns.as_slice());
        assert!(traffic.h2d_bytes >= IMAGE_BYTES, "{traffic:?}");
        assert!(traffic.d2h_bytes < 64 * 1024, "{traffic:?}");
        tracing::info!(warm, ms = elapsed.as_secs_f64() * 1000.0, ?traffic);
        elapsed
    };
    let mut warm = tracing::subscriber::with_default(subscriber, || {
        let _ = run(false);
        std::array::from_fn::<_, WARM_SAMPLES, _>(|_| run(true))
    });
    warm.sort_unstable();
    let median = warm[WARM_SAMPLES / 2];
    // Interim ceiling for pageable uploads, until image staging uses pinned memory.
    assert!(
        median <= Duration::from_millis(10),
        "32 MiB memory.image warm median {median:?} exceeds 10 ms, samples {warm:?}"
    );
}
