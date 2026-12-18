#![expect(clippy::unwrap_used, reason = "valid small circuit fixtures")]

use super::{BatchedForest, BatchedLayer, BitLeaves, ONE};
use crate::round::eq::eq_table;
use jolt_field::F128;
use jolt_poly::{eq_index, PointRef, UnivariatePoly};

struct Fixture {
    columns: usize,
    rows: usize,
    words: Vec<u64>,
    bases: Vec<F128>,
}

impl Fixture {
    fn new(columns: usize, rows: usize, seed: u32) -> Self {
        let words = (0..(1usize << (columns + rows)).div_ceil(64))
            .map(|_| 0xfd42_0ebc_8dc1_3a65_u64.rotate_right(seed))
            .collect();
        let bases = (0..1usize << rows)
            .map(|row| F128::from_raw((row as u128 + 1) * u128::from(seed) + 2))
            .collect();
        Self {
            columns,
            rows,
            words,
            bases,
        }
    }

    fn leaf(&self, column: usize, row: usize) -> F128 {
        if row >= 1 << self.rows {
            return ONE;
        }
        let column = column % (1 << self.columns);
        let bit = (column << self.rows) + row;
        if self.words[bit / 64] >> (bit % 64) & 1 == 1 {
            self.bases[row]
        } else {
            ONE
        }
    }
}

fn mle(table: &[[F128; 4]], point: &[F128]) -> [F128; 4] {
    let mut values = [F128::from_raw(0); 4];
    for (index, children) in table.iter().enumerate() {
        let weight = eq_index(&PointRef::low_to_high(point), index as u128);
        for (value, &child) in values.iter_mut().zip(children) {
            *value += weight * child;
        }
    }
    values
}

fn defining_quotient(
    table: &[[F128; 4]],
    center: &[F128],
    bound: &[F128],
    next: Option<F128>,
) -> F128 {
    let prefix = bound.iter().copied().chain(next).collect::<Vec<_>>();
    let unbound = &center[prefix.len()..];
    (0..1 << unbound.len())
        .map(|index| {
            let point = prefix
                .iter()
                .copied()
                .chain((0..unbound.len()).map(|bit| F128::from_raw(((index >> bit) & 1) as u128)))
                .collect::<Vec<_>>();
            let weight = eq_index(&PointRef::low_to_high(unbound), index as u128);
            weight * mle(table, &point).into_iter().product::<F128>()
        })
        .sum()
}

#[test]
fn virtual_messages_match_the_explicit_padded_circuit() {
    for fixtures in [
        vec![Fixture::new(0, 1, 3)],
        vec![
            Fixture::new(1, 3, 2),
            Fixture::new(2, 1, 3),
            Fixture::new(0, 2, 5),
        ],
    ] {
        let columns = fixtures.iter().map(|f| f.columns).max().unwrap();
        let rows = 2 * fixtures.iter().map(|f| f.rows).max().unwrap().div_ceil(2);
        let slots = fixtures.len().next_power_of_two().ilog2() as usize;
        let point_entry = |i: usize| F128::from_raw(i as u128 * 3);
        let mut point = (0..columns + slots).map(point_entry).collect::<Vec<_>>();
        let mut forests = fixtures
            .iter()
            .map(|f| {
                let leaves =
                    BitLeaves::new(&f.words, &f.bases, f.rows as u32, f.columns as u32).unwrap();
                let mut arities = vec![2; f.rows / 2];
                if f.rows % 2 != 0 {
                    arities.push(1);
                }
                BatchedForest::new(leaves, &arities, &eq_table(&point[..f.columns], None), rows)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        for parent_rows in (0..rows).step_by(2) {
            let subtree = 1 << (rows - parent_rows - 2);
            let table = (0..1 << (columns + parent_rows + slots))
                .map(|index| {
                    let column = index % (1 << columns);
                    let row = (index >> columns) % (1 << parent_rows);
                    let slot = index >> (columns + parent_rows);
                    std::array::from_fn(|child| {
                        fixtures.get(slot).map_or(ONE, |f| {
                            let first = (4 * row + child) * subtree;
                            (first..first + subtree)
                                .map(|i| f.leaf(column, i))
                                .product()
                        })
                    })
                })
                .collect::<Vec<_>>();
            let mut claim = defining_quotient(&table, &point, &[], None);
            let challenges = (0..point.len())
                .map(|i| F128::from_raw(7 + 5 * i as u128))
                .collect::<Vec<_>>();
            let mut kernel = BatchedLayer::new(
                &mut forests,
                &point,
                columns,
                parent_rows,
                rows - parent_rows - 2,
                None,
            )
            .unwrap();
            for (round, &challenge) in challenges.iter().enumerate() {
                let bind = round.checked_sub(1).map(|i| challenges[i]);
                let coefficients = kernel.advance(bind, claim).unwrap().unwrap();
                let polynomial = UnivariatePoly::new(coefficients);
                for evaluation in (0..=4).map(F128::from_raw) {
                    assert_eq!(
                        polynomial.evaluate(evaluation),
                        defining_quotient(&table, &point, &challenges[..round], Some(evaluation)),
                        "layer {}, round {round}, node {evaluation:?}",
                        parent_rows / 2
                    );
                }
                claim = polynomial.evaluate(challenge);
            }
            let final_bind = challenges.last().copied();
            assert!(kernel.advance(final_bind, claim).unwrap().is_none());
            let (children, ()) = kernel.finish().unwrap();
            assert_eq!(children.combined, mle(&table, &challenges));
            let selector = [F128::from_raw(23), F128::from_raw(42)];
            for (forest, native) in forests.iter_mut().zip(children.native()) {
                let coordinates = &selector[..native.len().ilog2() as usize];
                forest.set_claim(
                    native
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| v * eq_index(&PointRef::low_to_high(coordinates), i as u128))
                        .sum(),
                );
            }
            point = challenges[..columns]
                .iter()
                .copied()
                .chain(selector)
                .chain(challenges[columns..].iter().copied())
                .collect();
        }
    }
}
