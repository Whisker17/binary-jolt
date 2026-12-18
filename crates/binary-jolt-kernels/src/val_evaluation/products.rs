//! Fused cycle binds and node sums for the registered value group.

use super::columns::{bind_value, bound_pair, DenseBind, Selectors};
use super::{Sparse, Sums, ONE, ZERO};
use crate::round::eq::{eq_table, split_lt};
use crate::round::{linear_at_nodes, quadratic, quadratic_at_nodes, RoundError};
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_kernel_algorithms::lazy_ra::RoundReader;
use jolt_kernel_algorithms::TableError;
use rayon::prelude::*;

/// Sparse write entries per parallel task of [`write_sums`].
const WRITE_CHUNK: usize = 1 << 12;

/// Split-or-dense `lt(j, r_cycle)` table exposing outer `(high, equality)`
/// factors so `Products` can hoist `base + scale * low` per outer `hi` block.
pub(super) enum FactoredLt {
    Split {
        low: Vec<F128>,
        high: Vec<F128>,
        equality: Vec<F128>,
    },
    Dense(Vec<F128>),
}

impl FactoredLt {
    pub(super) fn new(point: &[F128]) -> Result<Self, RoundError> {
        let low_bits = point.len() / 2;
        if low_bits == 0 {
            return Ok(Self::Dense(Self::table(point)?));
        }
        Ok(Self::Split {
            low: Self::table(&point[..low_bits])?,
            high: Self::table(&point[low_bits..])?,
            equality: eq_table(&point[low_bits..], None),
        })
    }

    fn table(point: &[F128]) -> Result<Vec<F128>, RoundError> {
        let lt = split_lt(point)?;
        let pairs = 1usize << (point.len() - 1);
        let mut out = Vec::with_capacity(pairs * 2);
        for pair in 0..pairs {
            let (lo, hi) = lt.pair(pair)?;
            out.push(lo);
            out.push(hi);
        }
        Ok(out)
    }

    pub(super) fn bind(&mut self, challenge: F128) -> Result<(), TableError> {
        match self {
            Self::Split {
                low,
                high,
                equality,
            } => {
                Self::bind_slice(low, challenge);
                if low.len() == 1 {
                    let lo = low[0];
                    *self = Self::Dense(
                        high.iter()
                            .zip(equality.iter())
                            .map(|(&base, &scale)| base + scale * lo)
                            .collect(),
                    );
                }
            }
            Self::Dense(values) => Self::bind_slice(values, challenge),
        }
        Ok(())
    }

    fn bind_slice(values: &mut Vec<F128>, challenge: F128) {
        for row in 0..values.len() / 2 {
            values[row] = bind_value((values[2 * row], values[2 * row + 1]), challenge);
        }
        values.truncate(values.len() / 2);
    }

    #[inline]
    pub(super) fn pair(&self, pair: usize) -> Result<(F128, F128), TableError> {
        match self {
            Self::Split {
                low,
                high,
                equality,
            } => {
                let low_pairs = low.len() / 2;
                let hi = pair / low_pairs;
                let lo = pair % low_pairs;
                let base = high[hi];
                let scale = equality[hi];
                Ok((base + scale * low[2 * lo], base + scale * low[2 * lo + 1]))
            }
            Self::Dense(values) => Ok((values[2 * pair], values[2 * pair + 1])),
        }
    }
}

/// Unweighted register and RAM sums before round-independent `[c_val, c_final]` scaling.
#[derive(Clone, Copy, Default)]
pub(super) struct RawSums<T> {
    pub(super) reg_value: [T; 4],
    pub(super) reg_final: [T; 3],
    pub(super) ram_value: [T; 4],
    pub(super) ram_final: [T; 3],
}

impl RawSums<F128Accumulator> {
    fn merge(&mut self, rhs: Self) {
        for (left, right) in self
            .reg_value
            .iter_mut()
            .chain(&mut self.reg_final)
            .chain(&mut self.ram_value)
            .chain(&mut self.ram_final)
            .zip(
                rhs.reg_value
                    .into_iter()
                    .chain(rhs.reg_final)
                    .chain(rhs.ram_value)
                    .chain(rhs.ram_final),
            )
        {
            left.merge(right);
        }
    }

    fn reduce(self) -> RawSums<F128> {
        RawSums {
            reg_value: self.reg_value.map(Accumulator::reduce),
            reg_final: self.reg_final.map(Accumulator::reduce),
            ram_value: self.ram_value.map(Accumulator::reduce),
            ram_final: self.ram_final.map(Accumulator::reduce),
        }
    }
}

impl RawSums<F128> {
    pub(super) fn into_sums(self, register_coefficients: [F128; 2]) -> Sums<F128> {
        let [c_val, c_final] = register_coefficients;
        let registers = [
            c_val * self.reg_value[0] + c_final * self.reg_final[0],
            c_val * self.reg_value[1] + c_final * self.reg_final[1],
            c_val * self.reg_value[2] + c_final * self.reg_final[2],
            c_val * self.reg_value[3],
        ];
        Sums {
            registers,
            ram_value: self.ram_value,
            ram_final: self.ram_final,
        }
    }
}

pub(super) struct ProtectionRound<'a> {
    pub(super) linear: [F128; 2],
    pub(super) inner: &'a [F128],
    pub(super) outer: &'a [F128],
}

/// Per-`hi`-block inner accumulators, scaled once per `hi` block by `(base, scale)`.
#[derive(Default)]
struct BlockSums {
    reg_flat: [F128Accumulator; 3],
    reg_lt: [F128Accumulator; 4],
    ram_flat: [F128Accumulator; 3],
    ram_lt: [F128Accumulator; 4],
}

impl BlockSums {
    fn fold_into<const REGISTERS: bool, const RAM: bool>(
        self,
        sums: &mut RawSums<F128Accumulator>,
        base: F128,
        scale: F128,
    ) {
        if REGISTERS {
            let flat = self.reg_flat.map(Accumulator::reduce);
            let lt = self.reg_lt.map(Accumulator::reduce);
            for i in 0..3 {
                sums.reg_final[i].fmadd(ONE, flat[i]);
                if base != ZERO {
                    sums.reg_value[i].fmadd(base, flat[i]);
                }
                sums.reg_value[i].fmadd(scale, lt[i]);
            }
            sums.reg_value[3].fmadd(scale, lt[3]);
        }
        if RAM {
            let flat = self.ram_flat.map(Accumulator::reduce);
            let lt = self.ram_lt.map(Accumulator::reduce);
            for i in 0..3 {
                sums.ram_final[i].fmadd(ONE, flat[i]);
                if base != ZERO {
                    sums.ram_value[i].fmadd(base, flat[i]);
                }
                sums.ram_value[i].fmadd(scale, lt[i]);
            }
            sums.ram_value[3].fmadd(scale, lt[3]);
        }
    }
}

pub(super) struct Products<'a> {
    pub(super) columns: RoundReader<'a, F128, Selectors>,
    pub(super) lt: &'a FactoredLt,
    /// Whether registers are selected, so `columns` carry `Rd` before `S`.
    pub(super) registers: bool,
    pub(super) protection: Option<ProtectionRound<'a>>,
}

impl Products<'_> {
    pub(super) fn accumulate(
        &self,
        inc: &[F128],
        ra: Option<&[F128]>,
        chunk_len: usize,
    ) -> Result<RawSums<F128>, TableError> {
        if self.registers {
            self.accumulate_members::<true>(inc, ra, chunk_len)
        } else {
            self.accumulate_members::<false>(inc, ra, chunk_len)
        }
    }

    fn accumulate_members<const REGISTERS: bool>(
        &self,
        inc: &[F128],
        ra: Option<&[F128]>,
        chunk_len: usize,
    ) -> Result<RawSums<F128>, TableError> {
        reduce_sums(
            inc.par_chunks(2 * chunk_len)
                .enumerate()
                .map(|(chunk, inc)| {
                    let ra = ra.map(|ra| {
                        let start = chunk * 2 * chunk_len;
                        &ra[start..start + inc.len()]
                    });
                    let mut sums = RawSums::default();
                    let first_pair = chunk * chunk_len;
                    let pairs = inc.len() / 2;
                    match self.lt {
                        FactoredLt::Split {
                            low,
                            high,
                            equality,
                        } => {
                            let low_pairs = low.len() / 2;
                            let mut offset = 0;
                            while offset < pairs {
                                let pair = first_pair + offset;
                                let hi = pair / low_pairs;
                                let lo_start = pair % low_pairs;
                                let take = (low_pairs - lo_start).min(pairs - offset);
                                let mut inner = BlockSums::default();
                                for step in 0..take {
                                    let idx = offset + step;
                                    let u = [inc[2 * idx], inc[2 * idx + 1]];
                                    if u[0] == ZERO && u[1] == ZERO {
                                        continue;
                                    }
                                    let lo = lo_start + step;
                                    let l = (low[2 * lo], low[2 * lo + 1]);
                                    self.accumulate_pair::<REGISTERS>(
                                        &mut inner,
                                        &mut sums,
                                        pair + step,
                                        l,
                                        u,
                                        || ra.map(|ra| [ra[2 * idx], ra[2 * idx + 1]]),
                                    );
                                }
                                if ra.is_some() {
                                    inner.fold_into::<REGISTERS, true>(
                                        &mut sums,
                                        high[hi],
                                        equality[hi],
                                    );
                                } else {
                                    inner.fold_into::<REGISTERS, false>(
                                        &mut sums,
                                        high[hi],
                                        equality[hi],
                                    );
                                }
                                offset += take;
                            }
                        }
                        FactoredLt::Dense(values) => {
                            let mut inner = BlockSums::default();
                            for (offset, u) in inc.as_chunks::<2>().0.iter().enumerate() {
                                if u[0] == ZERO && u[1] == ZERO {
                                    continue;
                                }
                                let pair = first_pair + offset;
                                let l = (values[2 * pair], values[2 * pair + 1]);
                                self.accumulate_pair::<REGISTERS>(
                                    &mut inner,
                                    &mut sums,
                                    pair,
                                    l,
                                    *u,
                                    || ra.map(|ra| [ra[2 * offset], ra[2 * offset + 1]]),
                                );
                            }
                            if ra.is_some() {
                                inner.fold_into::<REGISTERS, true>(&mut sums, ZERO, ONE);
                            } else {
                                inner.fold_into::<REGISTERS, false>(&mut sums, ZERO, ONE);
                            }
                        }
                    }
                    Ok(sums)
                }),
        )
    }

    pub(super) fn bind_accumulate(
        &self,
        binding: DenseBind<'_>,
        challenge: F128,
        chunk_len: usize,
    ) -> Result<RawSums<F128>, TableError> {
        if self.registers {
            self.bind_accumulate_members::<true>(binding, challenge, chunk_len)
        } else {
            self.bind_accumulate_members::<false>(binding, challenge, chunk_len)
        }
    }

    fn bind_accumulate_members<const REGISTERS: bool>(
        &self,
        binding: DenseBind<'_>,
        challenge: F128,
        chunk_len: usize,
    ) -> Result<RawSums<F128>, TableError> {
        let DenseBind { inc, next_inc, ra } = binding;
        let chunks = next_inc
            .par_chunks_mut(2 * chunk_len)
            .zip(inc.par_chunks(4 * chunk_len))
            .enumerate();
        if let Some((ra, next_ra)) = ra {
            reduce_sums(chunks.zip(next_ra.par_chunks_mut(2 * chunk_len)).map(
                |((chunk, (next_inc, inc)), next_ra)| {
                    let start = chunk * 4 * chunk_len;
                    self.bind_chunk::<REGISTERS>(
                        DenseBind {
                            inc,
                            next_inc,
                            ra: Some((&ra[start..start + inc.len()], next_ra)),
                        },
                        challenge,
                        chunk * chunk_len,
                    )
                },
            ))
        } else {
            reduce_sums(chunks.map(|(chunk, (next_inc, inc))| {
                self.bind_chunk::<REGISTERS>(
                    DenseBind {
                        inc,
                        next_inc,
                        ra: None,
                    },
                    challenge,
                    chunk * chunk_len,
                )
            }))
        }
    }

    fn bind_chunk<const REGISTERS: bool>(
        &self,
        binding: DenseBind<'_>,
        challenge: F128,
        first_pair: usize,
    ) -> Result<RawSums<F128Accumulator>, TableError> {
        let DenseBind {
            inc,
            next_inc,
            mut ra,
        } = binding;
        // A zero increment chunk contributes no native products, but the next
        // round still needs its address column for pairs across chunk boundaries.
        if inc.iter().all(|&v| v == ZERO) {
            next_inc.fill(ZERO);
            if let Some((input, output)) = ra {
                if input.iter().all(|&v| v == input[0]) {
                    output.fill(input[0]);
                } else {
                    for (out, &[lo, hi]) in output.iter_mut().zip(input.as_chunks::<2>().0) {
                        *out = bind_value((lo, hi), challenge);
                    }
                }
            }
            return Ok(RawSums::default());
        }
        let has_ra = ra.is_some();
        let pairs = next_inc.len() / 2;
        let mut sums = RawSums::default();
        match self.lt {
            FactoredLt::Split {
                low,
                high,
                equality,
            } => {
                let low_pairs = low.len() / 2;
                let mut offset = 0;
                while offset < pairs {
                    let pair = first_pair + offset;
                    let hi = pair / low_pairs;
                    let lo_start = pair % low_pairs;
                    let take = (low_pairs - lo_start).min(pairs - offset);
                    let mut inner = BlockSums::default();
                    for step in 0..take {
                        let idx = offset + step;
                        let u = bound_pair(&inc[4 * idx..4 * idx + 4], challenge);
                        next_inc[2 * idx..2 * idx + 2].copy_from_slice(&u);
                        // Always bind `ram_ra` even when `u == [0, 0]`, since later rounds need it.
                        let ram = ra.as_mut().map(|(input, output)| {
                            let ram = bound_pair(&input[4 * idx..4 * idx + 4], challenge);
                            output[2 * idx..2 * idx + 2].copy_from_slice(&ram);
                            ram
                        });
                        if u[0] == ZERO && u[1] == ZERO {
                            continue;
                        }
                        let lo = lo_start + step;
                        let l = (low[2 * lo], low[2 * lo + 1]);
                        self.accumulate_pair::<REGISTERS>(
                            &mut inner,
                            &mut sums,
                            pair + step,
                            l,
                            u,
                            || ram,
                        );
                    }
                    if has_ra {
                        inner.fold_into::<REGISTERS, true>(&mut sums, high[hi], equality[hi]);
                    } else {
                        inner.fold_into::<REGISTERS, false>(&mut sums, high[hi], equality[hi]);
                    }
                    offset += take;
                }
            }
            FactoredLt::Dense(values) => {
                let mut inner = BlockSums::default();
                for offset in 0..pairs {
                    let u = bound_pair(&inc[4 * offset..4 * offset + 4], challenge);
                    next_inc[2 * offset..2 * offset + 2].copy_from_slice(&u);
                    let ram = ra.as_mut().map(|(input, output)| {
                        let ram = bound_pair(&input[4 * offset..4 * offset + 4], challenge);
                        output[2 * offset..2 * offset + 2].copy_from_slice(&ram);
                        ram
                    });
                    if u[0] == ZERO && u[1] == ZERO {
                        continue;
                    }
                    let pair = first_pair + offset;
                    let l = (values[2 * pair], values[2 * pair + 1]);
                    self.accumulate_pair::<REGISTERS>(&mut inner, &mut sums, pair, l, u, || ram);
                }
                if has_ra {
                    inner.fold_into::<REGISTERS, true>(&mut sums, ZERO, ONE);
                } else {
                    inner.fold_into::<REGISTERS, false>(&mut sums, ZERO, ONE);
                }
            }
        }
        Ok(sums)
    }

    #[inline(always)]
    fn accumulate_pair<const REGISTERS: bool>(
        &self,
        inner: &mut BlockSums,
        sums: &mut RawSums<F128Accumulator>,
        pair: usize,
        (l_lo, l_hi): (F128, F128),
        u: [F128; 2],
        ra: impl FnOnce() -> Option<[F128; 2]>,
    ) {
        let mut columns = [(ZERO, ZERO); 2];
        self.columns
            .lo_hi_all(pair, &mut columns[..=usize::from(REGISTERS)]);
        let (s_lo, s_hi) = columns[usize::from(REGISTERS)];
        let u_lin = [u[0], u[0] + u[1]];
        let nu = linear_at_nodes(u_lin);
        let u_nodes = [u_lin[0], nu[0], nu[1]];
        let l_lin = [l_lo, l_lo + l_hi];
        let nl = linear_at_nodes(l_lin);
        let l_nodes = [l_lin[0], nl[0], nl[1], l_lin[1]];

        if s_lo == ZERO && s_hi == ZERO {
            if REGISTERS {
                let (rd_lo, rd_hi) = columns[0];
                if rd_lo == ZERO && rd_hi == ZERO {
                    return;
                }
                let rd_lin = [rd_lo, rd_lo + rd_hi];
                let nrd = linear_at_nodes(rd_lin);
                let rd_nodes = [rd_lin[0], nrd[0], nrd[1]];
                for k in 0..3 {
                    if rd_nodes[k] != ZERO && u_nodes[k] != ZERO {
                        let p = rd_nodes[k] * u_nodes[k];
                        inner.reg_flat[k].add(p);
                        inner.reg_lt[k].fmadd(l_nodes[k], p);
                    }
                }
            }
            return;
        }

        // The unbound store indicator is Boolean. A single occupied endpoint
        // multiplies U by X or 1 + X, with no field products.
        let q3 = if s_lo == ZERO {
            if s_hi == ONE {
                [ZERO, u[0], u_lin[1]]
            } else {
                [ZERO, s_hi * u[0], s_hi * u_lin[1]]
            }
        } else if s_lo == ONE && s_hi == ZERO {
            [u[0], u[1], u_lin[1]]
        } else if s_lo == ONE && s_hi == ONE {
            [u[0], u_lin[1], ZERO]
        } else {
            quadratic([s_lo, s_lo + s_hi], u_lin)
        };
        let n3 = quadratic_at_nodes(q3);
        let su = [q3[0], n3[0], n3[1], q3[2]];
        let l_su_inf = l_nodes[3] * su[3];

        if REGISTERS {
            let (rd_lo, rd_hi) = columns[0];
            if rd_lo != ZERO || rd_hi != ZERO {
                let rd_lin = [rd_lo, rd_lo + rd_hi];
                let nrd = linear_at_nodes(rd_lin);
                let rd_nodes = [rd_lin[0], nrd[0], nrd[1], rd_lin[1]];
                for k in 0..3 {
                    let v = u_nodes[k] + su[k];
                    if rd_nodes[k] != ZERO && v != ZERO {
                        let p = rd_nodes[k] * v;
                        inner.reg_flat[k].add(p);
                        inner.reg_lt[k].fmadd(l_nodes[k], p);
                    }
                }
                if rd_nodes[3] != ZERO && l_su_inf != ZERO {
                    inner.reg_lt[3].fmadd(rd_nodes[3], l_su_inf);
                }
            }
        }

        // Protection adds `eq(r_cycle, j) * S(j) * U(j)` directly to `ram_value[0..3]`.
        if let Some(protection) = &self.protection {
            let scale = protection.inner[pair % protection.inner.len()]
                * protection.outer[pair / protection.inner.len()];
            let equality = protection.linear.map(|value| value * scale);
            let eq_nodes = linear_at_nodes(equality);
            sums.ram_value[0].fmadd(equality[0], su[0]);
            sums.ram_value[1].fmadd(eq_nodes[0], su[1]);
            sums.ram_value[2].fmadd(eq_nodes[1], su[2]);
        }

        if let Some(ra) = ra() {
            if ra[0] != ZERO || ra[1] != ZERO {
                let ra_lin = [ra[0], ra[0] + ra[1]];
                let nra = linear_at_nodes(ra_lin);
                let ra_nodes = [ra_lin[0], nra[0], nra[1], ra_lin[1]];
                for k in 0..3 {
                    if ra_nodes[k] != ZERO && su[k] != ZERO {
                        let p = ra_nodes[k] * su[k];
                        inner.ram_flat[k].add(p);
                        inner.ram_lt[k].fmadd(l_nodes[k], p);
                    }
                }
                if ra_nodes[3] != ZERO && l_su_inf != ZERO {
                    inner.ram_lt[3].fmadd(ra_nodes[3], l_su_inf);
                }
            }
        }
    }
}

fn reduce_sums(
    work: impl ParallelIterator<Item = Result<RawSums<F128Accumulator>, TableError>>,
) -> Result<RawSums<F128>, TableError> {
    Ok(work
        .try_reduce(RawSums::default, |mut left, right| {
            left.merge(right);
            Ok(left)
        })?
        .reduce())
}

/// Adds the history leg `lt*W` and the final leg `W` of the sparse write
/// column at nodes 0, 2 and 3; neither reaches the quartic leading term.
/// Both legs are linear in a pair's `W`, so each entry adds its own share.
pub(super) fn write_sums(
    writes: &Sparse,
    lt: &FactoredLt,
    sums: &mut Sums<F128>,
) -> Result<(), TableError> {
    let [history, last] = writes
        .entries()
        .par_chunks(WRITE_CHUNK)
        .map(|entries| {
            let mut endpoints = [ZERO; 2];
            let mut at = [F128Accumulator::default(); 3];
            for &(index, value) in entries {
                let (lo, hi) = lt.pair(index >> 1)?;
                let bit = index & 1;
                endpoints[bit] += value;
                at[bit].fmadd(if bit == 0 { lo } else { hi }, value);
                at[2].fmadd(lo + hi, value);
            }
            // Reconstruct from evaluations at zero, one and infinity once per chunk.
            let [a, b, c] = at.map(Accumulator::reduce);
            let history = quadratic_at_nodes([a, a + b + c, c]);
            let [even, odd] = endpoints;
            let last = linear_at_nodes([even, even + odd]);
            Ok::<_, TableError>([[a, history[0], history[1]], [even, last[0], last[1]]])
        })
        .try_reduce(
            || [[ZERO; 3]; 2],
            |mut left, right| {
                for (left, right) in left.iter_mut().flatten().zip(right.iter().flatten()) {
                    *left += *right;
                }
                Ok(left)
            },
        )?;
    for (index, (history, last)) in history.into_iter().zip(last).enumerate() {
        sums.ram_value[index] += history;
        sums.ram_final[index] += last;
    }
    Ok(())
}
