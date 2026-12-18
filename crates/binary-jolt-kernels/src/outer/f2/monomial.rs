use super::geometry::MonomialGeometry;
use super::{merge, OuterError, Sums, ONE, ZERO};
use crate::packed::bits::{gather, moebius};
use crate::packed::lift::compact_table;
use crate::packed::lift::{CompactLift, CompactView, LiftError};
use crate::par::CycleChunks;
use crate::round::eq::eq_table;
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct Exponent {
    digits: [usize; 5],
    pairs: [(usize, usize); 32],
    len: usize,
    red: usize,
    squared: bool,
}

impl Exponent {
    const fn new(k: usize, mut exponent: usize) -> Self {
        let mut result = Self {
            digits: [0; 5],
            pairs: [(0, 0); 32],
            len: 0,
            red: 0,
            squared: false,
        };
        let mut choices = 0;
        let mut bit = 0;
        while bit < k {
            let digit = exponent % 3;
            result.digits[bit] = digit;
            if digit != 0 {
                result.red |= 1 << bit;
            }
            if digit == 1 {
                choices += 1;
            }
            if digit == 2 {
                result.squared = true;
            }
            exponent /= 3;
            bit += 1;
        }
        result.len = 1 << choices;
        let mut choice = 0;
        while choice < result.len {
            let mut left = 0;
            let mut right = 0;
            let mut coordinate = 0;
            let mut bit = 0;
            while bit < k {
                match result.digits[bit] {
                    1 => {
                        let selected = (choice >> coordinate) & 1;
                        left |= selected << bit;
                        right |= (1 ^ selected) << bit;
                        coordinate += 1;
                    }
                    2 => {
                        left |= 1 << bit;
                        right |= 1 << bit;
                    }
                    _ => {}
                }
                bit += 1;
            }
            result.pairs[choice] = (left, right);
            choice += 1;
        }
        result
    }

    const fn squared_slot(k: usize, exponent: usize) -> usize {
        let mut slot = 0;
        let mut e = 0;
        while e < exponent {
            if Self::new(k, e).squared {
                slot += 1;
            }
            e += 1;
        }
        slot
    }

    #[inline(always)]
    fn product(&self, a: u64, b: u64, shift: usize) -> u64 {
        let mut product = 0;
        for &(left, right) in &self.pairs[..self.len] {
            product ^= (a >> (shift + left)) & (b >> (shift + right));
        }
        product
    }
}

struct Views<'a, const N: usize, const TABLES: usize, const COUNT: usize, const SQUARED: usize> {
    x: [CompactView<'a, N, TABLES>; COUNT],
    squared: [CompactView<'a, N, TABLES>; SQUARED],
}

pub(super) struct Monomial {
    x: Vec<CompactLift>,
    squared: Vec<CompactLift>,
    tables: Vec<F128>,
}

impl Monomial {
    pub(super) fn new(point: &[F128], rho: &[F128]) -> Result<Self, OuterError> {
        let k = point.len();
        if k > 5 {
            return Err(LiftError::Layout.into());
        }
        let geometry = MonomialGeometry::new(k);
        if rho.len() != geometry.weights {
            return Err(LiftError::Layout.into());
        }
        let count = geometry.count;
        let bits = geometry.bits;
        let table_size = geometry.n * geometry.tables;
        let mut tables = Vec::with_capacity((count + geometry.squared) * table_size);
        let mut x = Vec::with_capacity(count);
        let mut squared = Vec::with_capacity(geometry.squared);
        for exponent in 0..count {
            let description = Exponent::new(k, exponent);
            let mut scalar = ONE;
            let mut reduced = ONE;
            for (bit, &r) in point.iter().enumerate() {
                match description.digits[bit] {
                    1 => scalar *= r,
                    2 => scalar *= r * r,
                    _ => {}
                }
                if description.red >> bit & 1 != 0 {
                    reduced *= r;
                }
            }
            let mut lifts = |scalar| {
                let mut weights = [ZERO; 32];
                for (out, &weight) in weights.iter_mut().zip(rho) {
                    *out = weight * scalar;
                }
                CompactLift::new(&weights[..rho.len()], bits, &mut tables)
            };
            x.push(lifts(scalar)?);
            if description.squared {
                squared.push(lifts(scalar + reduced)?);
            }
        }
        Ok(Self { x, squared, tables })
    }

    #[inline(always)]
    fn term<
        const K: usize,
        const E: usize,
        const AT_ONE: bool,
        const N: usize,
        const TABLES: usize,
        const COUNT: usize,
        const SQUARED: usize,
    >(
        views: &Views<'_, N, TABLES, COUNT, SQUARED>,
        a: u64,
        b: u64,
        sums: &mut Sums,
    ) {
        let description = const { Exponent::new(K, E) };
        let product = description.product(a, b, 0);
        let x = product >> (1 << K);
        sums[1] += views.x[E].lift(gather(x, K + 1).unwrap_or(0));
        if const { Exponent::new(K, E).squared } {
            let squared_product = if AT_ONE {
                description.product(a ^ (a >> (1 << K)), b ^ (b >> (1 << K)), 0)
            } else {
                product
            };
            sums[0] += views.squared[const { Exponent::squared_slot(K, E) }]
                .lift(gather(squared_product, K + 1).unwrap_or(0));
        }
    }

    #[inline(always)]
    fn values<
        const K: usize,
        const AT_ONE: bool,
        const N: usize,
        const TABLES: usize,
        const COUNT: usize,
        const SQUARED: usize,
    >(
        views: &Views<'_, N, TABLES, COUNT, SQUARED>,
        lanes: [u64; 3],
    ) -> Sums {
        let mut sums = [ZERO; 2];
        let [a, b, _] = lanes;
        let a = moebius(a, K + 1).unwrap_or(0);
        let b = moebius(b, K + 1).unwrap_or(0);
        macro_rules! term {
            ($e:literal) => {
                Self::term::<K, $e, AT_ONE, N, TABLES, COUNT, SQUARED>(views, a, b, &mut sums)
            };
        }
        term!(0);
        if K >= 1 {
            term!(1);
            term!(2);
        }
        if K >= 2 {
            term!(3);
            term!(4);
            term!(5);
            term!(6);
            term!(7);
            term!(8);
        }
        sums
    }

    pub(super) fn pass<
        const K: usize,
        const AT_ONE: bool,
        const N: usize,
        const TABLES: usize,
        const COUNT: usize,
        const SQUARED: usize,
    >(
        &self,
        source: &[[u64; 3]],
        chunks: CycleChunks,
        lo: &[F128],
        hi: &[F128],
    ) -> Result<Sums, OuterError> {
        const {
            let geometry = MonomialGeometry::new(K);
            assert!(N == geometry.n);
            assert!(TABLES == geometry.tables);
            assert!(COUNT == geometry.count);
            assert!(SQUARED == geometry.squared);
        };
        let convert = |lifts: &[CompactLift]| {
            lifts
                .iter()
                .map(|lift| lift.view::<N, TABLES>(&self.tables))
                .collect::<Result<Vec<_>, LiftError>>()
        };
        let views = Views::<N, TABLES, COUNT, SQUARED> {
            x: convert(&self.x)?
                .try_into()
                .map_err(|_| LiftError::Layout)?,
            squared: convert(&self.squared)?
                .try_into()
                .map_err(|_| LiftError::Layout)?,
        };
        Ok(weighted_pass::<K>(source, chunks, lo, hi, |lanes| {
            Self::values::<K, AT_ONE, N, TABLES, COUNT, SQUARED>(&views, lanes)
        }))
    }
}

pub(super) fn weighted_pass<const K: usize>(
    source: &[[u64; 3]],
    chunks: CycleChunks,
    lo: &[F128],
    hi: &[F128],
    values: impl Fn([u64; 3]) -> Sums + Sync,
) -> Sums {
    let sums = (0..chunks.len() / chunks.chunk_len())
        .into_par_iter()
        .map(|chunk| {
            let mut total = [F128Accumulator::default(); 2];
            let start = chunk * chunks.chunk_len();
            let first_block = start / chunks.block_len();
            let blocks = chunks.chunk_len() / chunks.block_len();
            for (block, &high) in hi[first_block..first_block + blocks].iter().enumerate() {
                let mut inner = [F128Accumulator::default(); 2];
                let first = start + block * chunks.block_len();
                let cycles = &source[first..first + lo.len()];
                for (&low, &lanes) in lo.iter().zip(cycles) {
                    if lanes == [0; 3] {
                        continue;
                    }
                    let values = values(lanes);
                    if K != 0 {
                        inner[0].fmadd(low, values[0]);
                    }
                    inner[1].fmadd(low, values[1]);
                }
                if K != 0 {
                    total[0].fmadd(high, inner[0].reduce());
                }
                total[1].fmadd(high, inner[1].reduce());
            }
            total
        })
        .reduce(|| [F128Accumulator::default(); 2], merge);
    sums.map(Accumulator::reduce)
}

const JOINT: MonomialGeometry = MonomialGeometry::new(2);

/// With `L(a) = Σ_{s<4} eq(r,s)·a_s`, before row weighting,
/// `product[Δa + 16Δb] = ΔA(r)·ΔB(r)` is the X² coefficient.
/// `residual` stores `R(a,b) = L(a)L(b) + L(a & b) = A(r,0)B(r,0) + C(r,0)`,
/// under the caller's `C = A & B` contract for regular cycles.
/// Both tables use the same byte key, with the A nibble below B.
struct JointTable {
    product: [F128; JOINT.n * JOINT.n],
    residual: [F128; JOINT.n * JOINT.n],
}

pub(super) struct JointNibble {
    tables: Box<[JointTable; 8]>,
}

impl JointNibble {
    pub(super) fn new(point: &[F128], rho: &[F128]) -> Result<Self, OuterError> {
        if point.len() != 2 || rho.len() != JOINT.weights {
            return Err(LiftError::Layout.into());
        }
        let linear = compact_table::<{ JOINT.n }>(&eq_table(point, None))?;
        let product: [F128; JOINT.n * JOINT.n] =
            std::array::from_fn(|key| linear[key % JOINT.n] * linear[key / JOINT.n]);
        let residual: [F128; JOINT.n * JOINT.n] =
            std::array::from_fn(|key| product[key] + linear[(key % JOINT.n) & (key / JOINT.n)]);
        let tables: Box<[JointTable; 8]> = rho
            .iter()
            .map(|&weight| JointTable {
                product: product.map(|value| weight * value),
                residual: residual.map(|value| weight * value),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .map_err(|_| LiftError::Layout)?;
        Ok(Self { tables })
    }

    #[inline(always)]
    fn eval_cycle<const AT_ONE: bool>(&self, a: u64, b: u64) -> Sums {
        const LOW: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        // Form all eight endpoint keys in parallel. XOR of the packed
        // endpoints gives the eight slope keys in the same byte order.
        let even = (a & LOW) | ((b & LOW) << 4);
        let odd = ((a >> 4) & LOW) | (b & !LOW);
        let endpoint = if AT_ONE { odd } else { even }.to_le_bytes();
        let slope = (even ^ odd).to_le_bytes();
        let mut sums = [ZERO; 2];
        let mut add = |i: usize| {
            sums[0] += self.tables[i].residual[usize::from(endpoint[i])];
            sums[1] += self.tables[i].product[usize::from(slope[i])];
        };
        (0..4).for_each(&mut add);
        if a >> 32 != 0 && b >> 32 != 0 {
            (4..8).for_each(add);
        }
        sums
    }

    pub(super) fn pass<const AT_ONE: bool>(
        &self,
        source: &[[u64; 3]],
        chunks: CycleChunks,
        lo: &[F128],
        hi: &[F128],
    ) -> Sums {
        let sums = (0..chunks.len() / chunks.chunk_len())
            .into_par_iter()
            .map(|chunk| {
                let mut total = [F128Accumulator::default(); 2];
                let start = chunk * chunks.chunk_len();
                let first_block = start / chunks.block_len();
                let blocks = chunks.chunk_len() / chunks.block_len();
                for (block, &high) in hi[first_block..first_block + blocks].iter().enumerate() {
                    let mut inner = [F128Accumulator::default(); 2];
                    let first = start + block * chunks.block_len();
                    for (&low, &[a, b, _]) in lo.iter().zip(&source[first..first + lo.len()]) {
                        if a == 0 || b == 0 || a == u64::MAX || b == u64::MAX {
                            continue;
                        }
                        let [v0, v1] = self.eval_cycle::<AT_ONE>(a, b);
                        inner[0].fmadd(low, v0);
                        inner[1].fmadd(low, v1);
                    }
                    let s0 = inner[0].reduce();
                    if s0 != ZERO {
                        total[0].fmadd(high, s0);
                    }
                    let s1 = inner[1].reduce();
                    if s1 != ZERO {
                        total[1].fmadd(high, s1);
                    }
                }
                total
            })
            .reduce(|| [F128Accumulator::default(); 2], merge);
        sums.map(Accumulator::reduce)
    }
}
