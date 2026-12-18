use crate::support::{equality, on_pool, point, rng, ONE, POOLS, ZERO};
use binary_jolt_arith::SHEET_COLUMNS;
use binary_jolt_kernels::column_pass::{column_pass, ColumnPassError, ColumnPassPlan};
use binary_jolt_kernels::oracle::mle_at;
use jolt_field::F128;
use rand_chacha::rand_core::RngCore;
use rand_chacha::ChaCha20Rng;
use std::array::from_fn;

/// The extension of each bit column at `point`.
pub fn column_values(rows: &[[u64; 4]], point: &[F128]) -> [F128; SHEET_COLUMNS] {
    from_fn(|column| {
        let bit = |row: &[u64; 4]| (row[column / 64] >> (column % 64)) & 1;
        let table: Vec<_> = rows
            .iter()
            .map(|row| F128::from_raw(u128::from(bit(row))))
            .collect();
        mle_at(&table, point).unwrap()
    })
}

fn random_rows(count: usize, rng: &mut ChaCha20Rng) -> Vec<[u64; 4]> {
    (0..count).map(|_| from_fn(|_| rng.next_u64())).collect()
}

// keep: (c) every column at random and Boolean points, and over two cycle chunks on each pool
#[test]
fn columns_match_the_definition() {
    let mut rng = rng(0x0c01_1128);
    for log_t in 0..=8 {
        let rows = random_rows(1 << log_t, &mut rng);
        let vertex = |index: usize| {
            (0..log_t)
                .map(|bit| F128::from_raw(((index >> bit) & 1) as u128))
                .collect()
        };
        for point in (0..1 << log_t).map(vertex).chain([point(log_t, &mut rng)]) {
            assert_eq!(
                column_pass(&rows, &point).unwrap(),
                column_values(&rows, &point)
            );
        }
    }
    let rows = random_rows(1 << 13, &mut rng);
    let point = point(13, &mut rng);
    let expected = column_values(&rows, &point);
    for threads in POOLS {
        let columns = on_pool(threads, || column_pass(&rows, &point));
        assert_eq!(columns.unwrap(), expected);
    }
}

// keep: (a) a plan is reusable, exposes its split weights and evaluates only its row count
#[test]
fn plan_is_reusable() {
    let mut rng = rng(0xc011_130c);
    let point = point(5, &mut rng);
    let plan = ColumnPassPlan::new(32, &point).unwrap();
    let (low, high) = (plan.low(), plan.high());
    assert_eq!(plan.rows(), 32);
    assert_eq!(low.len() * high.len(), 32);
    for row in 0..32 {
        let weight = low[row % low.len()] * high[row / low.len()];
        assert_eq!(weight, equality(&point, row));
    }
    // One bit per word leaves a zero half in each.
    let sparse = (0..32)
        .map(|row| from_fn(|word| 1 << ((row + 11 * word) % 64)))
        .collect();
    for rows in [sparse, random_rows(32, &mut rng)] {
        assert_eq!(plan.evaluate(&rows).unwrap(), column_values(&rows, &point));
    }
    for actual in [0, 3, 16, 33, 64] {
        assert_eq!(
            plan.evaluate(&vec![[0; 4]; actual]),
            Err(ColumnPassError::RowsMismatch {
                expected: 32,
                actual
            })
        );
    }
    let scalar = ColumnPassPlan::new(1, &[]).unwrap();
    assert_eq!((scalar.low(), scalar.high()), (&[ONE][..], &[ONE][..]));
    assert_eq!(
        scalar.evaluate(&[[u64::MAX; 4]]).unwrap(),
        [ONE; SHEET_COLUMNS]
    );
}

// keep: (e) malformed row counts and point lengths
#[test]
fn malformed_dimensions_are_rejected() {
    for (rows, coordinates, expected) in [
        (0, 0, ColumnPassError::Rows { rows: 0 }),
        (12, 0, ColumnPassError::Rows { rows: 12 }),
        (
            16,
            5,
            ColumnPassError::PointLength {
                expected: 4,
                actual: 5,
            },
        ),
    ] {
        let result = column_pass(&vec![[0; 4]; rows], &vec![ZERO; coordinates]);
        assert_eq!(result, Err(expected));
    }
}

// keep: (c) sparse parts accumulate by XOR with literal values, and only nonzero words are bounded
#[test]
fn sparse_words_accumulate_across_parts() {
    let first = [
        (23, 1_u64 << 63),
        (20, 5),
        (4, u64::MAX),
        (22, 1 << 9),
        (u64::MAX, 0),
        (31, 1 << 63),
    ];
    let second = [(21, 0x0102), (23, 1 << 63), (20, 8), (22, 1 << 9)];
    let third = [(23, 1), (9, u64::MAX)];
    let parts: [&[(u64, u64)]; 3] = [&first, &second, &third];

    // Boolean point 5 selects words 20..24, whose XOR sums are 13, 258, 0, 1.
    let plan = ColumnPassPlan::new(8, &[ONE, ZERO, ONE]).unwrap();
    let mut expected = [ZERO; SHEET_COLUMNS];
    for column in [0, 2, 3, 65, 72, 192] {
        expected[column] = ONE;
    }
    assert_eq!(plan.evaluate_sparse(&parts).unwrap(), expected);
    assert_eq!(
        plan.evaluate_sparse(&[&[], &[]]).unwrap(),
        [ZERO; SHEET_COLUMNS]
    );
    for index in [32, u64::MAX] {
        assert_eq!(
            plan.evaluate_sparse(&[&[(index, 1)]]),
            Err(ColumnPassError::WordIndex { index, rows: 8 })
        );
    }

    // At (2,3,5), rows 1,2,5,7 have raw weights 16,20,20,30.
    let plan = ColumnPassPlan::new(8, &[2, 3, 5].map(F128::from_raw)).unwrap();
    let mut expected = [ZERO; SHEET_COLUMNS];
    expected[..64].fill(F128::from_raw(16));
    expected[64..128].fill(F128::from_raw(20));
    for (column, raw) in [
        (0, 4),
        (2, 4),
        (3, 4),
        (65, 0),
        (72, 0),
        (192, 20),
        (255, 30),
    ] {
        expected[column] = F128::from_raw(raw);
    }
    assert_eq!(plan.evaluate_sparse(&parts).unwrap(), expected);
}
