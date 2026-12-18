use super::*;
use binary_jolt_arith::SHEET_COLUMNS;
const ZERO: F128 = F128::from_raw(0);

// keep: (a) invalid lengths and aliased buffers fail before enqueue.
#[test]
fn column_descriptors_refuse_invalid_storage_before_effects() {
    let valid = BitsColumnsLaunch {
        rows: DevicePtr(256),
        rows_len: 8,
        equalities: DevicePtr(512),
        equalities_len: 3,
        low_len: 1,
        high_len: 2,
        partials: DevicePtr(768),
        partials_len: SHEET_COLUMNS as u64,
        cycles: 2,
        live_rows: 2,
        suffix_weight: ZERO,
        sheet: 0,
        blocks: 1,
    };
    assert!(valid.valid());
    let mutations: [fn(&mut BitsColumnsLaunch); 26] = [
        |v| v.cycles = 0,
        |v| v.cycles = 3,
        |v| v.cycles = 1 << 63,
        |v| v.live_rows = 0,
        |v| v.live_rows = 3,
        |v| v.low_len = 0,
        |v| v.low_len = 3,
        |v| v.low_len = 2,
        |v| v.high_len = 0,
        |v| v.high_len = 3,
        |v| v.high_len = 1,
        |v| v.rows_len = 7,
        |v| v.rows_len = u64::MAX,
        |v| v.equalities_len = 2,
        |v| v.equalities_len = u64::MAX,
        |v| v.partials_len = 255,
        |v| v.partials_len = u64::MAX,
        |v| v.rows = DevicePtr(0),
        |v| v.equalities = DevicePtr(0),
        |v| v.partials = DevicePtr(0),
        |v| v.rows = v.equalities,
        |v| v.rows = v.partials,
        |v| v.equalities = v.partials,
        |v| v.blocks = 0,
        |v| v.blocks = 2,
        |v| v.low_len = 1 << 63,
    ];
    for mutate in mutations {
        let mut bad = valid.clone();
        mutate(&mut bad);
        assert!(!bad.valid());
        assert!(bits_columns_args(&bad).is_none());
    }
    let reduce = BitsColumnsReduceLaunch {
        partials: DevicePtr(768),
        partials_len: SHEET_COLUMNS as u64,
        blocks: 1,
        out: DevicePtr(1024),
        out_len: SHEET_COLUMNS as u64,
    };
    assert!(reduce.valid());
    let mutations: [fn(&mut BitsColumnsReduceLaunch); 9] = [
        |v| v.blocks = 0,
        |v| v.blocks = 4097,
        |v| v.partials_len = 255,
        |v| v.partials_len = u64::MAX,
        |v| v.out_len = 255,
        |v| v.out_len = u64::MAX,
        |v| v.partials = DevicePtr(0),
        |v| v.out = DevicePtr(0),
        |v| v.out = v.partials,
    ];
    for mutate in mutations {
        let mut bad = reduce.clone();
        mutate(&mut bad);
        assert!(!bad.valid());
        assert!(bits_columns_reduce_args(&bad).is_none());
    }
}

// keep: (c) every packed column matches its defining sum, including the padded suffix.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: requires CUDA"]
#[expect(clippy::unwrap_used, reason = "fixed native table geometry")]
fn device_kernels_packed_bits_columns_match_defining_sums() {
    use crate::{native_suite::extent, Device, Shape};
    use binary_jolt_arith::BitsRow;
    use binary_jolt_kernels::column_pass::{column_pass, ColumnPassPlan};
    use jolt_poly::{EqPolynomial, PointRef};
    const ONE: F128 = F128::from_raw(1);
    const HIGH: F128 = F128::from_raw((1 << 127) | (1 << 83) | 0x9b);
    const POISON: F128 = F128::from_raw(u128::MAX);
    const GUARDS: usize = 7;

    let mut shape = Shape::new(8, 1, vec![]);
    let rows_id = shape.table::<u64>((4 << 15) + GUARDS, 0..=0).unwrap();
    let eq_id = shape.table::<F128>(512, 0..=0).unwrap();
    let partial_id = shape
        .table::<F128>(128 * SHEET_COLUMNS + GUARDS, 0..=0)
        .unwrap();
    let out_id = shape.table::<F128>(SHEET_COLUMNS + GUARDS, 0..=0).unwrap();
    let device = Device::new(0, &shape).unwrap();
    let ctx = device.begin().unwrap();
    for log_t in [0, 1, 2, 5, 7, 8, 9, 10, extent(13, 3), extent(15, 4)] {
        let cycles = 1 << log_t;
        for recipe in 0..7 {
            let mut rows: Vec<BitsRow> = (0..cycles)
                .map(|cycle| match recipe {
                    0 => [0; 4],
                    1 => [u64::MAX; 4],
                    2 => {
                        let mut row = [0; 4];
                        row[(cycle % SHEET_COLUMNS) / 64] = 1 << (cycle % 64);
                        row
                    }
                    _ => std::array::from_fn(|word| {
                        (cycle as u64 * 0x9e37_79b9 + word as u64 + 3)
                            .rotate_left((cycle % 64) as u32)
                    }),
                })
                .collect();
            let point: Vec<_> = (0..log_t)
                .map(|bit| match recipe {
                    1 => ONE,
                    2 => HIGH + F128::from_raw(bit as u128),
                    4 => ZERO,
                    5 => ONE,
                    _ => [HIGH, ZERO, ONE, HIGH + ONE][bit % 4],
                })
                .collect();
            let live_rows = if recipe >= 4 {
                (cycles / 3).max(1)
            } else {
                cycles
            };
            if live_rows < cycles {
                let stall = rows[live_rows];
                rows[live_rows..].fill(stall);
            }
            let suffix_weight = EqPolynomial::suffix_sum(&PointRef::low_to_high(&point), live_rows);
            let plan = ColumnPassPlan::new(cycles, &point).unwrap();
            let equalities: Vec<_> = plan.low().iter().chain(plan.high()).copied().collect();
            let mut words: Vec<_> = rows.iter().flatten().copied().collect();
            words.extend([u64::MAX; GUARDS]);
            let blocks = live_rows.div_ceil(256).min(4096);

            let packed = ctx.reserve(rows_id, words.len()).unwrap();
            let equality = ctx.reserve(eq_id, equalities.len()).unwrap();
            let partials = ctx
                .reserve(partial_id, blocks * SHEET_COLUMNS + GUARDS)
                .unwrap();
            let output = ctx.reserve(out_id, SHEET_COLUMNS + GUARDS).unwrap();
            ctx.write_host(&packed, &words).unwrap();
            ctx.write_host(&equality, &equalities).unwrap();
            ctx.write_host(&partials, &vec![POISON; partials.len()])
                .unwrap();
            ctx.write_host(&output, &[POISON; SHEET_COLUMNS + GUARDS])
                .unwrap();
            let columns = BitsColumnsLaunch {
                rows: DevicePtr(packed.device().addr() as u64),
                rows_len: packed.len() as u64,
                equalities: DevicePtr(equality.device().addr() as u64),
                equalities_len: equality.len() as u64,
                low_len: plan.low().len() as u64,
                high_len: plan.high().len() as u64,
                partials: DevicePtr(partials.device_mut().addr() as u64),
                partials_len: partials.len() as u64,
                cycles: cycles as u64,
                live_rows: live_rows as u64,
                suffix_weight,
                sheet: 0,
                blocks: blocks as u32,
            };
            let reduce = BitsColumnsReduceLaunch {
                partials: columns.partials,
                partials_len: columns.partials_len,
                blocks: blocks as u64,
                out: DevicePtr(output.device_mut().addr() as u64),
                out_len: output.len() as u64,
            };
            ctx.launch(
                "packed columns",
                [&packed.ordered_fields(), &equality, &partials, &output].into_iter(),
                |stream| {
                    // SAFETY: four disjoint leases cover the inputs and both outputs until readback.
                    unsafe { enqueue_snapshot_columns(stream, &columns, &reduce) }
                },
            )
            .unwrap();
            let values = output.to_host().unwrap();
            let weights: Vec<F128> = (0..cycles)
                .map(|cycle| {
                    point
                        .iter()
                        .enumerate()
                        .map(|(bit, &p)| ONE + p + F128::from_raw(((cycle >> bit) & 1) as u128))
                        .product()
                })
                .collect();
            let expected: [F128; SHEET_COLUMNS] = std::array::from_fn(|column| {
                rows.iter()
                    .zip(&weights)
                    .filter(|(row, _)| (row[column / 64] >> (column % 64)) & 1 != 0)
                    .map(|(_, weight)| *weight)
                    .sum()
            });
            assert_eq!(
                &values[..SHEET_COLUMNS],
                expected,
                "t{log_t} recipe{recipe}"
            );
            assert_eq!(column_pass(&rows, &point).unwrap(), expected);
            assert_eq!(&values[SHEET_COLUMNS..], &[POISON; GUARDS]);
            let partial_values = partials.to_host().unwrap();
            assert_eq!(&partial_values[blocks * SHEET_COLUMNS..], &[POISON; GUARDS]);
            if recipe == 0 {
                assert!(partial_values[..blocks * SHEET_COLUMNS]
                    .iter()
                    .all(|&value| value == ZERO));
            }
            assert_eq!(packed.to_host().unwrap(), words);
            assert_eq!(equality.to_host().unwrap(), equalities);
        }
    }
}
