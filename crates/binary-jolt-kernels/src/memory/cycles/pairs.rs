use crate::simd::{self, Sums};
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
            let [a0, a1, v0, v1] =
                simd::bind([a[0], a[2], v[0], v[2]], [a[1], a[3], v[1], v[3]], r);
            *out_a = [a0, a1];
            *out_v = [v0 + start, v1 + start];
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
            simd::bind([x0, x2, x4, x6], [x1, x3, x5, x7], r)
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
        #[cfg(all(target_arch = "x86_64", not(feature = "binary-mul-count")))]
        if !ONE && low.len().is_multiple_of(2) {
            let mut lanes = Sums::default();
            for &[w, z] in low.as_chunks::<2>().0 {
                let Some(([a, b], [p, q])) = pairs.next() else {
                    break;
                };
                let ([c, d], [s, t]) = pairs.next().unwrap_or_default();
                let [a, b, c, d] = simd::mul([a, b, c, d], [w, w, z, z]);
                lanes.fmadd::<4>([a, a + b, c, c + d], [p, p + q, s, s + t]);
            }
            let [a, b, c, d] = lanes.reduce();
            totals[0].fmadd(outer, a + c);
            totals[1].fmadd(outer, b + d);
            continue;
        }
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

/// The nine evaluations on a 3×3 grid split into four corners, four
/// edge differences and one mixed difference.
#[derive(Default)]
pub(super) struct QuadSums {
    pub(super) corners: Sums,
    edges: Sums,
    center: F128Accumulator,
}

impl QuadSums {
    #[inline(always)]
    pub(super) fn add(&mut self, x: [F128; 4], y: [F128; 4]) {
        let edges = |[a, b, c, d]: [F128; 4]| [a + b, c + d, a + c, b + d];
        self.corners.fmadd::<4>(x, y);
        let (u, v) = (edges(x), edges(y));
        self.edges.fmadd::<4>(u, v);
        self.center.fmadd(u[0] + u[1], v[0] + v[1]);
    }

    pub(super) fn reduce(self) -> [[F128; 3]; 3] {
        let [a, b, c, d] = self.corners.reduce();
        let [ab, cd, ac, bd] = self.edges.reduce();
        [[a, ab, b], [ac, self.center.reduce(), bd], [c, cd, d]]
    }
}
