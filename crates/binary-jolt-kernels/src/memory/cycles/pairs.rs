use super::bind_pair;
use jolt_field::{Accumulator, F128Accumulator, F128};

/// One chunk of one member's bound pass: the output halves.
pub(super) struct Job<'a> {
    pub(super) out_a: &'a mut [F128],
    pub(super) out_v: &'a mut [F128],
}

impl Job<'_> {
    /// Binds each input quad of `[a, v]` at `r` into an output pair;
    /// `start` is what the bound `v` lacks.
    pub(super) fn run<const ONE: bool>(
        self,
        quads: impl Iterator<Item = ([F128; 4], [F128; 4])>,
        low: &[F128],
        high: &[F128],
        r: F128,
        start: F128,
    ) -> [F128; 3] {
        let outputs =
            (self.out_a.as_chunks_mut::<2>().0.iter_mut()).zip(self.out_v.as_chunks_mut::<2>().0);
        let pairs = quads.zip(outputs).map(|((a, v), (out_a, out_v))| {
            *out_a = [bind_pair([a[0], a[1]], r), bind_pair([a[2], a[3]], r)];
            *out_v = [
                bind_pair([v[0], v[1]], r) + start,
                bind_pair([v[2], v[3]], r) + start,
            ];
            (*out_a, *out_v)
        });
        sum_pairs::<ONE>(low, high, pairs)
    }
}

/// A column's quads.
pub(super) fn quads(column: &[F128]) -> impl Iterator<Item = [F128; 4]> + '_ {
    column.as_chunks::<4>().0.iter().copied()
}

/// A column's quads after binding its pairs at `r`, from eight entries each.
pub(super) fn bound_quads(column: &[F128], r: F128) -> impl Iterator<Item = [F128; 4]> + '_ {
    column
        .as_chunks::<8>()
        .0
        .iter()
        .map(move |&[x0, x1, x2, x3, x4, x5, x6, x7]| {
            [
                bind_pair([x0, x1], r),
                bind_pair([x2, x3], r),
                bind_pair([x4, x5], r),
                bind_pair([x6, x7], r),
            ]
        })
}

/// Equality-weighted sums over consecutive blocks of `2·low.len()` entries, one
/// block per `high` weight: `[Σ e·a0·v0, Σ e·(a0 + a1)(v0 + v1), Σ e·a1·v1]`,
/// the last only with `ONE`.
pub(super) fn sum_pairs<const ONE: bool>(
    low: &[F128],
    high: &[F128],
    mut pairs: impl Iterator<Item = ([F128; 2], [F128; 2])>,
) -> [F128; 3] {
    let mut totals = [F128Accumulator::default(); 3];
    for &outer in high {
        let mut inner = [F128Accumulator::default(); 3];
        for ((a, [v0, v1]), &weight) in pairs.by_ref().take(low.len()).zip(low) {
            let [a0, a1] = a.map(|entry| weight * entry);
            inner[0].fmadd(a0, v0);
            inner[1].fmadd(a0 + a1, v0 + v1);
            if ONE {
                inner[2].fmadd(a1, v1);
            }
        }
        for (total, sum) in totals.iter_mut().zip(inner) {
            total.fmadd(outer, sum.reduce());
        }
    }
    totals.map(Accumulator::reduce)
}
