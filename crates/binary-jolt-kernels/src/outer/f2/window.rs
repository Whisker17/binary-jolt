use super::geometry::WindowGeometry;
use super::{merge, Sums, ZERO};
use crate::packed::lift::{compact_table, LiftError};
use crate::par::CycleChunks;
use crate::round::eq::eq_table;
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;

/// The lift tables of position round `k = point.len()`, each of `2^width`
/// entries: the table of pair `p` and unit `u` at index
/// `p * units + u`, weighted by `rho[p]`, then the unweighted
/// table of each unit. Unit `u` of a lane word's pair `p` at endpoint `x` is
/// its `width` bits at offset `((2p + x) units + u) width`.
pub(super) fn window_tables(point: &[F128], rho: &[F128]) -> Result<Vec<F128>, LiftError> {
    if point.len() > 5 {
        return Err(LiftError::Layout);
    }
    let WindowGeometry {
        width,
        n,
        c: tables,
        units,
        ..
    } = WindowGeometry::new(point.len());
    if rho.len() != tables / units {
        return Err(LiftError::Layout);
    }
    let bits = eq_table(point, None);
    let lift = |weights: &[F128]| -> Result<Vec<F128>, LiftError> {
        Ok(match width {
            1 => compact_table::<2>(weights)?.to_vec(),
            2 => compact_table::<4>(weights)?.to_vec(),
            4 => compact_table::<16>(weights)?.to_vec(),
            _ => compact_table::<256>(weights)?.to_vec(),
        })
    };
    let mut out = Vec::with_capacity((tables + units) * n);
    for table in 0..tables {
        let weight = rho[table / units];
        let unit = &bits[(table % units) * width..][..width];
        out.extend(lift(
            &unit.iter().map(|&bit| bit * weight).collect::<Vec<_>>(),
        )?);
    }
    for unit in bits.chunks_exact(width) {
        out.extend(lift(unit)?);
    }
    Ok(out)
}

pub(super) struct Window<
    const K: usize,
    const N: usize,
    const A: usize,
    const C: usize,
    const UNITS: usize,
> {
    weighted: [[F128; N]; C],
    b: [[F128; N]; UNITS],
}

#[inline(always)]
fn lift_u16(tables: &[[F128; 256]], word: u16) -> F128 {
    tables[0][(word & 0xff) as usize] + tables[1][(word >> 8) as usize]
}

#[inline(always)]
fn lift_u32(tables: &[[F128; 256]], word: u32) -> F128 {
    let lo = word as u16;
    let mut acc = tables[0][(lo & 0xff) as usize] + tables[1][(lo >> 8) as usize];
    let hi = (word >> 16) as u16;
    if hi != 0 {
        acc += tables[2][(hi & 0xff) as usize] + tables[3][(hi >> 8) as usize];
    }
    acc
}

impl<const K: usize, const N: usize, const A: usize, const C: usize, const UNITS: usize>
    Window<K, N, A, C, UNITS>
{
    pub(super) fn new(point: &[F128], rho: &[F128]) -> Result<Self, LiftError> {
        const {
            let geometry = WindowGeometry::new(K);
            assert!(N == geometry.n);
            assert!(A == geometry.a);
            assert!(C == geometry.c);
            assert!(UNITS == geometry.units);
        };
        if point.len() != K {
            return Err(LiftError::Layout);
        }
        let tables = window_tables(point, rho)?;
        let mut tables = tables.as_chunks::<N>().0.iter();
        let mut next = || tables.next().copied().ok_or(LiftError::Layout);
        let mut weighted = [[ZERO; N]; C];
        for table in &mut weighted {
            *table = next()?;
        }
        let mut b = [[ZERO; N]; UNITS];
        for table in &mut b {
            *table = next()?;
        }
        Ok(Self { weighted, b })
    }

    #[inline(always)]
    fn eval_cycle<const AT_ONE: bool>(&self, a: u64, b: u64, c: u64) -> [F128; 2] {
        if K == 3 && N == 256 && UNITS == 1 {
            // 4 byte pairs: weighted[p][a_e ^ a_o] == weighted[p][a_e] + weighted[p][a_o].
            let mut s0 = F128Accumulator::default();
            let mut s1 = F128Accumulator::default();
            let mut cv = ZERO;
            let b_tbl = &self.b[0];
            for pair in 0..4 {
                let shift = 16 * pair;
                let a_pair = ((a >> shift) & 0xffff) as u32;
                let b_pair = ((b >> shift) & 0xffff) as u32;
                let c_ep = ((c >> (shift + if AT_ONE { 8 } else { 0 })) & 0xff) as usize;
                let w_tbl = &self.weighted[pair];
                cv += w_tbl[c_ep];
                if a_pair == 0 || b_pair == 0 {
                    continue;
                }
                let a_even = (a_pair & 0xff) as usize;
                let a_odd = (a_pair >> 8) as usize;
                let b_even = (b_pair & 0xff) as usize;
                let b_odd = (b_pair >> 8) as usize;
                let (a_ep, b_ep) = if AT_ONE {
                    (a_odd, b_odd)
                } else {
                    (a_even, b_even)
                };
                s0.fmadd(w_tbl[a_ep], b_tbl[b_ep]);
                s1.fmadd(w_tbl[a_even ^ a_odd], b_tbl[b_even ^ b_odd]);
            }
            return [s0.reduce() + cv, s1.reduce()];
        }
        if K == 4 && N == 256 && UNITS == 2 {
            // 2 u16 pairs.
            let weighted: &[[F128; 256]] = bytemuck_slice(&self.weighted);
            let b_tbl: &[[F128; 256]] = bytemuck_slice(&self.b);
            let mut s0 = F128Accumulator::default();
            let mut s1 = F128Accumulator::default();
            let mut cv = ZERO;
            for pair in 0..2 {
                let shift = 32 * pair;
                let a_half = (a >> shift) as u32;
                let b_half = (b >> shift) as u32;
                let c_ep = (c >> (shift + if AT_ONE { 16 } else { 0 })) as u16;
                let w_tbl = &weighted[pair * 2..pair * 2 + 2];
                cv += lift_u16(w_tbl, c_ep);
                if a_half == 0 || b_half == 0 {
                    continue;
                }
                let a_even = a_half as u16;
                let a_odd = (a_half >> 16) as u16;
                let b_even = b_half as u16;
                let b_odd = (b_half >> 16) as u16;
                if a_odd == 0 && b_odd == 0 && !AT_ONE {
                    let p = lift_u16(w_tbl, a_even) * lift_u16(b_tbl, b_even);
                    s0.add(p);
                    s1.add(p);
                    continue;
                }
                let (a_ep, b_ep) = if AT_ONE {
                    (a_odd, b_odd)
                } else {
                    (a_even, b_even)
                };
                s0.fmadd(lift_u16(w_tbl, a_ep), lift_u16(b_tbl, b_ep));
                s1.fmadd(
                    lift_u16(w_tbl, a_even ^ a_odd),
                    lift_u16(b_tbl, b_even ^ b_odd),
                );
            }
            return [s0.reduce() + cv, s1.reduce()];
        }
        if K == 5 && N == 256 && UNITS == 4 {
            // 1 u32 pair.
            let weighted: &[[F128; 256]] = bytemuck_slice(&self.weighted);
            let b_tbl: &[[F128; 256]] = bytemuck_slice(&self.b);
            let a_lo = a as u32;
            let a_hi = (a >> 32) as u32;
            let b_lo = b as u32;
            let b_hi = (b >> 32) as u32;
            let c_ep = if AT_ONE { (c >> 32) as u32 } else { c as u32 };
            let cv = if c_ep != 0 {
                lift_u32(weighted, c_ep)
            } else {
                ZERO
            };
            let (a_ep, b_ep) = if AT_ONE { (a_hi, b_hi) } else { (a_lo, b_lo) };
            if (!AT_ONE && a_hi == 0 && b_hi == 0) || (AT_ONE && a_lo == 0 && b_lo == 0) {
                let p = if a_ep != 0 && b_ep != 0 {
                    lift_u32(weighted, a_ep) * lift_u32(b_tbl, b_ep)
                } else {
                    ZERO
                };
                return [p + cv, p];
            }
            let p0 = if a_ep != 0 && b_ep != 0 {
                lift_u32(weighted, a_ep) * lift_u32(b_tbl, b_ep)
            } else {
                ZERO
            };
            let da = a_lo ^ a_hi;
            let db = b_lo ^ b_hi;
            let p1 = if da != 0 && db != 0 {
                lift_u32(weighted, da) * lift_u32(b_tbl, db)
            } else {
                ZERO
            };
            return [p0 + cv, p1];
        }
        let mut sums = [F128Accumulator::default(); 2];
        let width = WindowGeometry::new(K).width;
        let index = |word: u64, unit: usize| ((word >> (width * unit)) & (N as u64 - 1)) as usize;
        for pair in 0..C / UNITS {
            let mut av = [ZERO; 2];
            let mut bv = [ZERO; 2];
            let mut cv = ZERO;
            for byte in 0..UNITS {
                let even = pair * 2 * UNITS + byte;
                let odd = even + UNITS;
                let table = &self.weighted[pair * UNITS + byte];
                av[0] += table[index(a, even)];
                av[1] += table[index(a, odd)];
                bv[0] += self.b[byte][index(b, even)];
                bv[1] += self.b[byte][index(b, odd)];
                cv += table[index(c, if AT_ONE { odd } else { even })];
            }
            let endpoint = usize::from(AT_ONE);
            sums[0].fmadd(av[endpoint], bv[endpoint]);
            sums[0].add(cv);
            sums[1].fmadd(av[0] + av[1], bv[0] + bv[1]);
        }
        sums.map(Accumulator::reduce)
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
                    for (&low, &[a, b, c]) in lo.iter().zip(&source[first..first + lo.len()]) {
                        if ((a == 0 || b == 0) && c == 0)
                            || (a == u64::MAX && c == b)
                            || (b == u64::MAX && c == a)
                        {
                            continue;
                        }
                        let [v0, v1] = self.eval_cycle::<AT_ONE>(a, b, c);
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

#[inline(always)]
fn bytemuck_slice<const N: usize, const M: usize>(tables: &[[F128; N]; M]) -> &[[F128; 256]] {
    tables.as_flattened().as_chunks::<256>().0
}
