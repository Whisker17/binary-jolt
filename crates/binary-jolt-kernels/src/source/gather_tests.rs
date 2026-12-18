#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use super::{GroupPlan, OptionalGroup};
use jolt_field::{Zero, F128};
use jolt_kernel_algorithms::lazy_ra::{ChunkIndexSource, LazyRaError};
use jolt_kernel_algorithms::TableError;

/// The group's digits behind the trait's default gathers, which look each
/// digit up through [`ChunkIndexSource::index`].
struct ByIndex(OptionalGroup);

impl ChunkIndexSource for ByIndex {
    fn num_columns(&self) -> usize {
        self.0.num_columns()
    }
    fn cycles(&self) -> usize {
        self.0.cycles()
    }
    fn index(&self, column: usize, cycle: usize) -> Option<usize> {
        self.0.index(column, cycle)
    }
}

fn group(
    digit_widths: &[usize],
    cycles: usize,
    mut byte: impl FnMut(usize) -> u8,
) -> OptionalGroup {
    let plan = GroupPlan {
        columns: (0..digit_widths.len()).collect(),
        widths: digit_widths.to_vec(),
        cycles,
    };
    let bytes = (0..plan.len()).map(&mut byte).collect();
    OptionalGroup::from_bytes(plan, bytes).unwrap()
}

fn assert_gathers_match(
    group: &OptionalGroup,
    tables: &[Vec<F128>],
    width: usize,
    result: Result<(), LazyRaError>,
) {
    let oracle = ByIndex(group.clone());
    let columns = tables.len();
    let rows = group.cycles() / (2 * width);
    for row in 0..rows {
        let mut found = vec![(F128::zero(), F128::zero()); columns];
        let mut expected = found.clone();
        assert_eq!(group.gather_pairs(tables, width, row, &mut found), result);
        if result.is_ok() {
            oracle
                .gather_pairs(tables, width, row, &mut expected)
                .unwrap();
        }
        assert_eq!(found, expected, "pairs at width {width}, row {row}");
    }
    let mut found = vec![vec![F128::zero(); 2 * rows]; columns];
    let mut expected = found.clone();
    for row in 0..2 * rows {
        let mut out: Vec<&mut [F128]> = found.iter_mut().map(Vec::as_mut_slice).collect();
        assert_eq!(
            group.gather_values(tables, width, row, &mut out, row),
            result
        );
        if result.is_ok() {
            let mut out: Vec<&mut [F128]> = expected.iter_mut().map(Vec::as_mut_slice).collect();
            oracle
                .gather_values(tables, width, row, &mut out, row)
                .unwrap();
        }
    }
    assert_eq!(found, expected, "values at width {width}");
}

// keep: (b) the optional-group gathers took a power-of-two width and a nonempty table
#[test]
fn optional_group_gathers_match_the_index_defaults() {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let digit_widths = [7, 3, 0];
    let cycles = 48;
    let present = group(&digit_widths, cycles, |index| {
        let bound = 1_u64 << digit_widths[index % digit_widths.len()];
        u8::try_from(next() % (bound + 1)).unwrap()
    });
    let absent = group(&digit_widths, cycles, |_| 0);
    for width in [1, 3, 8] {
        // A length of `width · 2^w + 2` leaves a remainder at widths 3 and 8.
        for extra in [0, 2] {
            let tables: Vec<Vec<F128>> = (digit_widths.iter())
                .map(|&bits| {
                    let len = width * (1 << bits) + extra;
                    (0..len)
                        .map(|_| F128::from_raw(u128::from(next())))
                        .collect()
                })
                .collect();
            let result = if extra == 0 || width == 1 {
                Ok(())
            } else {
                Err(LazyRaError::Table(TableError::RowShape))
            };
            assert_gathers_match(&present, &tables, width, result);
        }
        let empty = vec![Vec::new(); digit_widths.len()];
        assert_gathers_match(&absent, &empty, width, Ok(()));
    }
}
